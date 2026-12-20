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
TRAIN_BATCH_SIZE = 32
BASE_MICROBATCH_TOKENS = 3072
BASE_EVAL_BATCH = 24
TINY_EVAL_BATCH = 48
THRESHOLDS = np.arange(-8, 8.25, 0.25)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def split_train(train, val):
    conflict = train.groupby('payload').target.transform('nunique').gt(1)
    overlap = train.payload.isin(val.payload) | train.chat_id.isin(val.chat_id)
    clean = train.loc[~conflict & ~overlap].drop_duplicates('payload')

    assert clean.chat_id.is_unique

    dev = clean.groupby(['vertical', clean.target.ne('NONE')]).sample(frac=.15, random_state=42)
    return clean.drop(dev.index).reset_index(drop=True), dev.reset_index(drop=True)


def target_spans(text, pattern, bounds, offset):
    starts = {left: offset + i for i, (left, _) in enumerate(bounds)}
    ends = {right: offset + i for i, (_, right) in enumerate(bounds)}
    for match in pattern.finditer(text):
        first = starts.get(match.start())
        last = ends.get(match.end())
        if first is not None and last is not None and last - first < MAX_ANSWER:
            yield first, last


def make_windows(frame, tokenizer, training=False):
    sep = tokenizer.sep_token_id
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

            #Маскируем позиции продавца
            if msg['side']:
                offsets.extend([None] * len(bounds))
            else:
                offsets.extend((i, left, right) for left, right in bounds)
                if pattern:
                    spans.extend(target_spans(texts[i], pattern, bounds, start))
            ids.append(sep)
            offsets.append(None)

        if pattern and not spans:
            skipped += 1
            continue

        width = LIMIT - len(prefix) - 1

        for left in range(0, len(ids), width - OVERLAP):
            right = left + width
            seq = prefix + ids[left:right] + [sep]

            loc = [None] * len(prefix) + offsets[left:right] + [None]
            #Без ответа обе границы указывают на CLS
            labels = (0, 0)
            shift = len(prefix) - left
            for first, last in spans:
                if left <= first and last < right:
                    labels = (first + shift, last + shift)

            if any(loc):
                windows.append((row.Index, seq, loc, labels))

            if right >= len(ids):
                break

    print(f'Диалогов {len(frame)}, окон {len(windows)}, пропущено {skipped}', flush=True)
    return windows


def batches(windows, batch_size, shuffle=False):
    order = sorted(windows, key=lambda w: len(w[1]))
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

    if shuffle:
        random.shuffle(groups)

    for group in groups:
        size = (len(group[-1][1]) + 7) // 8 * 8
        ids = np.zeros((len(group), size), dtype=np.int64)
        valid = np.zeros_like(ids, dtype=bool)

        for i, (_, seq, loc, _) in enumerate(group):
            ids[i, :len(seq)] = seq
            valid[i, :len(seq)] = [x is not None for x in loc]

        valid[:, 0] = True
        yield group, torch.as_tensor(ids, device=DEVICE), torch.as_tensor(valid, device=DEVICE)


def forward(model, ids, valid):
    with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
        output = model(input_ids=ids, attention_mask=ids.ne(0))

    return torch.stack([output.start_logits, output.end_logits], dim=1).float().masked_fill(
        ~valid[:, None, :], -1e4)


@torch.inference_mode()
def decode(model, frame, windows, batch_size=BASE_EVAL_BATCH):
    model.eval()
    scores = np.full(len(frame), -np.inf)
    answers = np.full(len(frame), 'NONE', dtype=object)
    messages = frame.messages.tolist()

    for group, ids, valid in batches(windows, batch_size):
        logits = forward(model, ids, valid).cpu().numpy()
        for (idx, _, positions, _), (start_logits, end_logits) in zip(group, logits):
            null_score = start_logits[0] + end_logits[0]
            for first, position in enumerate(positions):
                if position is None:
                    continue
                turn, left, _ = position
                text = messages[idx][turn]['text']
                for last in range(first, min(first + MAX_ANSWER, len(positions))):
                    end = positions[last]
                    if end is None or end[0] != turn:
                        break
                    score = start_logits[first] + end_logits[last] - null_score
                    if score > scores[idx]:
                        candidate = text[left:end[2]].strip()
                        if candidate:
                            answers[idx], scores[idx] = candidate, score
    return answers, scores


def evaluate(frame, pred):
    rows = {}
    for v, part in frame.groupby('vertical'):
        guess, gold = pred[part.index], part.target.to_numpy()

        p, t = sum(guess != 'NONE'), sum(gold != 'NONE')
        c = sum((guess == gold) & (gold != 'NONE'))

        rows[v] = [p, t, c, c/max(p, 1), c/max(t, 1), 2*c/max(p+t, 1)]
    return pd.DataFrame.from_dict(rows, orient='index',
                                  columns=['P','T','C','precision','recall','f1'])


def calibrate(dev, answers, scores):
    accepted = scores[:, None] >= THRESHOLDS

    gold = dev.target.to_numpy()
    correct = ((answers == gold) & (gold != 'NONE'))[:, None]

    f1 = []

    for _, part in dev.groupby('vertical'):
        mask = accepted[part.index]
        f1.append(2 * (mask & correct[part.index]).sum(0) /
                  (mask.sum(0) + part.target.ne('NONE').sum()))

    macro = np.mean(f1, axis=0)

    return float(macro.max()), float(THRESHOLDS[macro.argmax()])


def model_dir(base):
    return ROOT / 'artifacts' / 'rubert_base_qa' if base else OUT


def train_model(train, dev, epochs, base=False):
    output_dir = model_dir(base)
    output_dir.mkdir(exist_ok=True, parents=True)
    eval_batch = BASE_EVAL_BATCH if base else TINY_EVAL_BATCH
    local = BASE.parent / 'rubert-base' if base else BASE
    remote = 'DeepPavlov/rubert-base-cased' if base else 'cointegrated/rubert-tiny2'
    source = local if local.is_dir() else remote
    opts = {} if local.is_dir() else {'revision': BASE_REV if base else REV}

    tok = AutoTokenizer.from_pretrained(source, **opts)
    net = BertForQuestionAnswering.from_pretrained(source, weights_only=True, **opts).to(DEVICE)
    trainable = sum(param.numel() for param in net.parameters() if param.requires_grad)
    print('Слоёв', net.config.num_hidden_layers, 'Обучаемых параметров', trainable, flush=True)

    assert tok.is_fast and tok.pad_token_id == 0

    training = make_windows(train, tok, True)
    validation = make_windows(dev, tok)

    batch_size = TRAIN_BATCH_SIZE
    steps = ((len(training) + batch_size - 1) // batch_size) * epochs
    optim = torch.optim.AdamW(net.parameters(), lr=3e-5 if base else 7e-5,
                              weight_decay=0.01, fused=DEVICE == 'cuda')
    sched = get_linear_schedule_with_warmup(optim, int(0.08 * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')

    best = -1
    history = []

    for epoch in range(1, epochs + 1):
        net.train()
        losses = []

        started = time.monotonic()
        for step, (batch, ids, valid) in enumerate(batches(training, batch_size, True), 1):
            labels = torch.tensor([w[3] for w in batch], device=DEVICE)

            optim.zero_grad(set_to_none=True)

            #Накапливаем градиенты по частям чтобы ограничить расход видеопамяти
            micro = min(batch_size, BASE_MICROBATCH_TOKENS // ids.shape[1]) if base else batch_size
            batch_loss = 0
            for start in range(0, len(batch), micro):
                sl = slice(start, start + micro)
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

        dev_f1, threshold = calibrate(dev, *decode(net, dev, validation, eval_batch))
        report = dict(epoch=epoch, loss=torch.stack(losses).mean().item(),
                      dev_macro_f1=dev_f1, threshold=threshold, seconds=round(time.monotonic()-started, 1))

        history.append(report)

        print(report, flush=True)
        if dev_f1 > best:
            best = dev_f1

            net.save_pretrained(output_dir)
            tok.save_pretrained(output_dir)

            (output_dir / 'selection.json').write_text(json.dumps(report), encoding='utf8')
        pd.DataFrame(history).to_csv(output_dir / 'history.csv', index=False)


def save_results(output, metrics, base):
    if base:
        name = 'RuBERT-base QA'
        predictions = 'val_rubert_base_qa.csv'
        previous = 'val_baseline_comparison_rubert.csv'
        comparison = 'val_baseline_comparison_rubert_base.csv'
    else:
        name = 'RuBERT-tiny2 QA'
        predictions = 'val_rubert_qa.csv'
        previous = 'val_baseline_comparison_catboost.csv'
        comparison = 'val_baseline_comparison_rubert.csv'

    output.to_csv(DATA / predictions, index=False)
    metrics.to_csv(model_dir(base) / 'val_metrics.csv')

    if (DATA / previous).exists():
        table = pd.read_csv(DATA / previous, index_col=0)
    else:
        table = pd.DataFrame(columns=[*metrics.index, 'Macro-F1'])
    table.loc[name] = {**metrics.f1.to_dict(), 'Macro-F1': metrics.f1.mean()}
    table.to_csv(DATA / comparison)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['tiny2', 'base'], default='tiny2')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--eval-only', action='store_true')

    args = parser.parse_args()
    base = args.model == 'base'
    output_dir = model_dir(base)
    eval_batch = BASE_EVAL_BATCH if base else TINY_EVAL_BATCH

    set_seed(42)

    torch.set_num_threads(4)

    print(DEVICE, torch.__version__, flush=True)

    def read(name):
        df = pd.read_csv(DATA/name, dtype=str, keep_default_na=False)
        df['messages'] = df.payload.map(json.loads)
        return df

    val = read('val.csv')

    if not args.eval_only:
        train_model(*split_train(read('train.csv'), val), args.epochs or (3 if base else 5), base)

    report = json.loads((output_dir / 'selection.json').read_text(encoding='utf8'))

    model = BertForQuestionAnswering.from_pretrained(output_dir).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(output_dir)

    inputs = val.drop(columns='target')
    answers, scores = decode(model, inputs, make_windows(inputs, tokenizer), eval_batch)
    pred = np.where(scores >= report['threshold'], answers, 'NONE')

    assert all(p and (p == 'NONE' or any(not m['side'] and p in m['text'] for m in chat))
               for p, chat in zip(pred, val.messages))

    metrics = evaluate(val, pred)
    print(metrics, 'Macro-F1', metrics.f1.mean())

    output = val[['chat_id']].assign(target_price=pred)

    assert output.chat_id.is_unique

    save_results(output, metrics, base)


if __name__ == '__main__':
    main()
