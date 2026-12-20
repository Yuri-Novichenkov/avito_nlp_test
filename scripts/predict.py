import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import rubert_qa as qa


def predict_test(frame, model_dir):
    """Возвращает исходный фрагмент цены или NONE для каждого диалога"""
    config = json.loads((model_dir / 'selection.json').read_text(encoding='utf-8'))
    tokenizer = qa.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = qa.BertForQuestionAnswering.from_pretrained(model_dir, local_files_only=True).to(qa.DEVICE)
    windows = qa.make_windows(frame, tokenizer)
    candidates, scores = qa.decode(model, frame, windows)

    #Используем тот же порог который был выбран на внутренней выборке
    prices = np.where(scores >= config['threshold'], candidates, 'NONE')
    return frame[['chat_id']].assign(target_price=prices)


def validate_answer(frame, answer):
    """Проверяет идентификаторы и наличие каждой цены в сообщениях покупателя"""
    if list(answer.columns) != ['chat_id', 'target_price']:
        raise ValueError('Неверные столбцы ответа')
    if not answer.chat_id.equals(frame.chat_id) or not answer.chat_id.is_unique or answer.chat_id.eq('').any():
        raise ValueError('Проверьте идентификаторы и порядок строк')
    for price, messages in zip(answer.target_price, frame.messages):
        if price == 'NONE':
            continue
        if not price.strip() or not any(not msg['side'] and price in msg['text'] for msg in messages):
            raise ValueError('Цена отсутствует в репликах покупателя')


def main():
    """Загружает тестовые диалоги и проверяет результат после записи CSV"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=qa.ROOT / 'answer.csv')
    args = parser.parse_args()
    qa.torch.set_num_threads(4)
    frame = pd.read_csv(qa.DATA / 'test.csv', dtype=str, keep_default_na=False)
    frame['messages'] = frame.payload.map(json.loads)
    answer = predict_test(frame, qa.ROOT / 'artifacts' / 'rubert_base_qa')
    validate_answer(frame, answer)

    #Сохраняем ведущие нули идентификаторов и запятые внутри цен
    answer.to_csv(args.output, index=False, encoding='utf-8')
    restored = pd.read_csv(args.output, dtype=str, keep_default_na=False)
    if not restored.equals(answer):
        raise ValueError('После записи CSV изменились значения')
    print(args.output, 'Диалогов', len(answer), 'Цен', answer.target_price.ne('NONE').sum())


if __name__ == '__main__':
    main()
