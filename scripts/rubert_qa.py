import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import (AutoTokenizer, BertForQuestionAnswering,
                          get_linear_schedule_with_warmup, set_seed)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
BASE = ROOT / 'artifacts' / 'rubert-tiny2'
OUT = ROOT / 'artifacts' / 'rubert_qa'
REV = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'
BASE_REV = '4036cab694767a299f2b9e6492909664d9414229'
CATEGORIES = dict(Goods='товары', Services='услуги', Realty='недвижимость', Transport='транспорт')
LIMIT, OVERLAP, MAX_ANSWER = 256, 48, 16

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def split_train(train, val):
    """Очищает обучающие данные и выделяет внутреннюю выборку с учётом вертикали и наличия цены"""
    #Удаляем все варианты противоречивой разметки до удаления дублей
    conflict = train.groupby('payload').target.transform('nunique').gt(1)
    overlap = train.payload.isin(val.payload) | train.chat_id.isin(val.chat_id)
    clean = train.loc[~conflict & ~overlap].drop_duplicates('payload')

    assert clean.chat_id.is_unique

    dev = clean.groupby(['vertical', clean.target.ne('NONE')]).sample(frac=.15, random_state=42)
    return clean.drop(dev.index).reset_index(drop=True), dev.reset_index(drop=True)


def make_windows(frame, tokenizer, training=False):
    """Возвращает окна с индексом диалога токенами границами исходного текста и позициями ответа"""
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id

    prefixes = {v: tokenizer.encode(f'{name}. Сколько готов заплатить покупатель?')
                for v, name in CATEGORIES.items()}

    roles = [tokenizer.encode(role, add_special_tokens=False)
             for role in ['Покупатель:', 'Продавец:']]

    windows = []
    skipped = 0

    for row in frame.itertuples():
        prefix = prefixes[row.vertical]
        ids, offsets, spans = [], [], []
        target = row.target if training else 'NONE'
        pattern = re.compile(r'(?<!\d)' + re.escape(target) + r'(?!\d)') if target != 'NONE' else None

        texts = [m['text'] for m in row.messages]
        enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False)

        for i, msg in enumerate(row.messages):
            role = roles[int(msg['side'])]
            ids.extend(role)

            offsets.extend([None] * len(role))
            start = len(ids)

            bounds = enc['offset_mapping'][i]
            ids.extend(enc['input_ids'][i])

            #Сохраняем текст продавца в контексте и запрещаем выбирать из него ответ
            if msg['side']:
                offsets.extend([None] * len(bounds))
            else:
                offsets.extend((i, a, b) for a, b in bounds)
                if pattern:
                    starts = {a: start+k for k, (a, _) in enumerate(bounds)}
                    ends = {b: start+k for k, (_, b) in enumerate(bounds)}
                    for hit in pattern.finditer(texts[i]):
                        if hit.start() in starts and hit.end() in ends:
                            l, r = starts[hit.start()], ends[hit.end()]
                            if r-l < MAX_ANSWER:
                                spans.append((l, r))
            ids.append(sep)
            offsets.append(None)

        #Пропускаем только обучающие примеры без точного выравнивания
        if pattern and not spans:
            skipped += 1
            continue

        width = LIMIT - len(prefix) - 1

        for left in range(0, len(ids), width-OVERLAP):
            right = left + width
            seq = prefix + ids[left:right] + [sep]

            loc = [None] * len(prefix) + offsets[left:right] + [None]
            #Нулевая позиция соответствует CLS и означает отсутствие ответа в окне
            labels = (0, 0)

            for l, r in spans:
                if left <= l and r < right:
                    labels = (l-left+len(prefix), r-left+len(prefix))

            if any(loc):
                windows.append((row.Index, seq, loc, labels))

            if right >= len(ids):
                break

    print(f'Диалогов {len(frame)} окон {len(windows)} пропущено обучающих примеров с ценой {skipped}', flush=True)
    return windows


def batches(windows, batch_size, shuffle=False):

    """Группирует окна по длине и строит маску допустимых позиций ответа"""
    order = sorted(windows, key=lambda w: len(w[1]))
    groups = [order[i:i+batch_size] for i in range(0, len(order), batch_size)]

    if shuffle:
        random.shuffle(groups)

    for group in groups:
        size = (max(len(w[1]) for w in group)+7)//8*8
        ids = np.zeros((len(group), size), dtype=np.int64)
        valid = np.zeros_like(ids, dtype=bool)

        for i, (_, seq, loc, _) in enumerate(group):
            ids[i, :len(seq)] = seq
            valid[i, :len(seq)] = [x is not None for x in loc]

        #Оставляем возможность выбрать NONE для любого окна
        valid[:, 0] = True
        yield group, torch.as_tensor(ids, device=DEVICE), torch.as_tensor(valid, device=DEVICE)


def forward(model, ids, valid):
    """Вычисляет оценки начала и конца фрагмента и маскирует недоступные позиции"""
    with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
        output = model(input_ids=ids, attention_mask=ids.ne(0))

    return torch.stack([output.start_logits, output.end_logits], dim=1).float().masked_fill(
        ~valid[:, None, :], -1e4)


@torch.inference_mode()
def decode(model, frame, windows):
    """Возвращает лучший фрагмент каждого диалога и разность его оценки с оценкой пустого ответа"""
    model.eval()
    scores = np.full(len(frame), -np.inf)

    answers = np.full(len(frame), 'NONE', dtype=object)
    messages = frame.messages.tolist()

    for group, ids, valid in batches(windows, 24 if model.config.num_hidden_layers == 12 else 48):
        logits = forward(model, ids, valid).cpu().numpy()
        for (idx, _, loc, _), (start, end) in zip(group, logits):
            #Сравниваем каждый фрагмент с пустым ответом внутри того же окна
            null = start[0]+end[0]
            for a, pos in enumerate(loc):
                if pos is None:
                    continue
                turn, left, _ = pos
                for b in range(a, min(a+MAX_ANSWER, len(loc))):
                    if loc[b] is None or loc[b][0] != turn:
                        break
                    score = start[a] + end[b] - null
                    if score > scores[idx]:
                        #Копируем исходный текст для сохранения регистра и внутренних пробелов
                        text = messages[idx][turn]['text'][left:loc[b][2]].strip()
                        if text:
                            answers[idx], scores[idx] = text, score
    return answers, scores


def evaluate(frame, pred):
    """Считает точные совпадения и метрики отдельно по вертикалям"""
    rows = {}
    for v, part in frame.groupby('vertical'):
        guess, gold = pred[part.index], part.target.to_numpy()

        p, t = sum(guess != 'NONE'), sum(gold != 'NONE')
        c = sum((guess == gold) & (gold != 'NONE'))

        rows[v] = [p, t, c, c/max(p, 1), c/max(t, 1), 2*c/max(p+t, 1)]
    return pd.DataFrame.from_dict(rows, orient='index',
                                  columns=['P','T','C','precision','recall','f1'])


def calibrate(dev, answers, scores):
    """Выбирает общий порог с максимальным средним F1 на внутренней выборке"""
    #Каждая вертикаль имеет одинаковый вес при выборе порога
    grid = np.arange(-8, 8.1, .25)
    accepted = scores[:, None] >= grid

    gold = dev.target.to_numpy()
    correct = ((answers == gold) & (gold != 'NONE'))[:, None]

    f1 = []

    for _, part in dev.groupby('vertical'):
        mask = accepted[part.index]
        f1.append(2 * (mask & correct[part.index]).sum(0) /
                  (mask.sum(0) + part.target.ne('NONE').sum()))

    macro = np.mean(f1, axis=0)

    return float(macro.max()), float(grid[macro.argmax()])


def train_model(train, dev, epochs, base=False):

    """Дообучает модель и сохраняет веса и порог лучшей эпохи"""
    local = BASE.parent / 'rubert-base' if base else BASE
    remote = 'DeepPavlov/rubert-base-cased' if base else 'cointegrated/rubert-tiny2'
    source = local if local.is_dir() else remote
    opts = {} if local.is_dir() else {'revision': BASE_REV if base else REV}

    tok = AutoTokenizer.from_pretrained(source, **opts)
    net = BertForQuestionAnswering.from_pretrained(source, weights_only=True, **opts).to(DEVICE)
    print('layers', net.config.num_hidden_layers, 'trainable', sum(p.numel() for p in net.parameters() if p.requires_grad), flush=True)

    assert tok.is_fast and tok.pad_token_id == 0

    training = make_windows(train, tok, True)
    validation = make_windows(dev, tok)

    batch_size = 32
    steps = ((len(training)+batch_size-1)//batch_size)*epochs
    optim = torch.optim.AdamW(net.parameters(), lr=3e-5 if base else 7e-5, weight_decay=.01, fused=DEVICE=='cuda')
    sched = get_linear_schedule_with_warmup(optim, int(.08*steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE=='cuda')

    best = -1
    history = []

    for epoch in range(1, epochs+1):

        net.train()
        losses = []

        started = time.monotonic()
        for step, (batch, ids, valid) in enumerate(batches(training, batch_size, True), 1):
            labels = torch.tensor([w[3] for w in batch], device=DEVICE)

            optim.zero_grad(set_to_none=True)

            #Накапливаем градиенты по частям чтобы ограничить расход видеопамяти
            micro = min(batch_size, 3072 // ids.shape[1]) if base else batch_size
            batch_loss = 0
            for a in range(0, len(batch), micro):
                sl = slice(a, a+micro)
                logits = forward(net, ids[sl], valid[sl])
                loss = F.cross_entropy(logits.flatten(0, 1), labels[sl].flatten(),
                                       reduction='sum') / labels.numel()
                scaler.scale(loss).backward()
                batch_loss = batch_loss + loss.detach()
            scaler.unscale_(optim)

            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)

            scaler.step(optim)
            scaler.update()

            sched.step()

            losses.append(batch_loss)
            if step % 100 == 0:
                print(epoch, step, 'loss', round(torch.stack(losses[-100:]).mean().item(), 4),
                      'seconds', round(time.monotonic()-started), flush=True)

        dev_f1, threshold = calibrate(dev, *decode(net, dev, validation))
        report = dict(epoch=epoch, loss=torch.stack(losses).mean().item(),
                      dev_macro_f1=dev_f1, threshold=threshold, seconds=round(time.monotonic()-started, 1))

        history.append(report)

        print(report, flush=True)
        #Сохраняем порог вместе с весами соответствующей эпохи
        if dev_f1 > best:
            best = dev_f1

            net.save_pretrained(OUT)
            tok.save_pretrained(OUT)

            (OUT/'selection.json').write_text(json.dumps(report), encoding='utf8')
        pd.DataFrame(history).to_csv(OUT/'history.csv', index=False)


def main():
    """Запускает обучение или загружает сохранённые веса для оценки на валидации"""
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['tiny2', 'base'], default='tiny2')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--eval-only', action='store_true')

    args = parser.parse_args()
    base = args.model == 'base'
    if base:
        OUT = ROOT / 'artifacts' / 'rubert_base_qa'

    set_seed(42)

    torch.set_num_threads(4)

    print(DEVICE, torch.__version__, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)

    def read(name):
        """Читает диалоги со строковыми идентификаторами и разбирает сообщения"""
        df = pd.read_csv(DATA/name, dtype=str, keep_default_na=False)
        df['messages'] = df.payload.map(json.loads)
        return df

    val = read('val.csv')

    if not args.eval_only:
        train_model(*split_train(read('train.csv'), val), args.epochs or (3 if base else 5), base)

    report = json.loads((OUT/'selection.json').read_text(encoding='utf8'))

    model = BertForQuestionAnswering.from_pretrained(OUT).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(OUT)

    inputs = val.drop(columns='target')
    answers, scores = decode(model, inputs, make_windows(inputs, tokenizer))
    pred = np.where(scores >= report['threshold'], answers, 'NONE')

    assert all(p and (p == 'NONE' or any(not m['side'] and p in m['text'] for m in chat))
               for p, chat in zip(pred, val.messages))

    metrics = evaluate(val, pred)
    print(metrics, 'Macro-F1', metrics.f1.mean())

    output = val[['chat_id']].assign(target_price=pred)

    assert output.chat_id.is_unique

    output.to_csv(DATA/('val_rubert_base_qa.csv' if base else 'val_rubert_qa.csv'), index=False)

    metrics.to_csv(OUT/'val_metrics.csv')
    prev = DATA/('val_baseline_comparison_rubert.csv' if base else 'val_baseline_comparison_catboost.csv')
    previous = pd.read_csv(prev, index_col=0) if prev.exists() else pd.DataFrame(columns=[*metrics.index, 'Macro-F1'])
    previous.loc['RuBERT-base QA' if base else 'RuBERT-tiny2 QA'] = {**metrics.f1.to_dict(), 'Macro-F1': metrics.f1.mean()}
    previous.to_csv(DATA/('val_baseline_comparison_rubert_base.csv' if base else 'val_baseline_comparison_rubert.csv'))


if __name__ == '__main__':
    main()
