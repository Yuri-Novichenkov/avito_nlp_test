import unittest
import pandas as pd
from transformers import AutoTokenizer
from scripts.rubert_qa import BASE, DATA, OUT, REV, make_windows, split_train


class TestQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Загружает токенизатор один раз для всех проверок"""
        if (OUT / 'tokenizer.json').exists():
            cls.tok = AutoTokenizer.from_pretrained(OUT, local_files_only=True)

        elif BASE.is_dir():
            cls.tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)

        else:
            cls.tok = AutoTokenizer.from_pretrained('cointegrated/rubert-tiny2', revision=REV)

    def test_long_dialogue(self):
        """Проверяет извлечение из длинного диалога с одинаковой ценой у обеих сторон"""
        price = '12,5к'

        messages = [
            {'text': 'Уточню ' * 510, 'side': False},
            {'text': 'За 12,5к?', 'side': True},
            {'text': 'Дам 12,5к!', 'side': False}]

        frame = pd.DataFrame([dict(vertical='Goods', messages=messages, target=price)])
        windows = make_windows(frame, self.tok, training=True)

        self.assertGreater(len(windows), 1)
        self.assertIn((0, 0), [w[3] for w in windows])
        self.assertTrue(any(w[3] != (0, 0) for w in windows))

        for _, _, loc, (a, b) in windows:
            self.assertTrue(all(x is None or x[0] != 1 for x in loc))

            if a:
                self.assertEqual(messages[2]['text'][loc[a][1]:loc[b][2]], price)

    def test_digit_boundaries_and_no_answer(self):
        """Проверяет границы числа и обработку диалогов без ответа"""
        row = dict(vertical='Goods', messages=[dict(text='15000', side=False)])
        train = pd.DataFrame([dict(row, target='500'), dict(row, target='NONE')])
        windows = make_windows(train, self.tok, training=True)

        self.assertEqual([(w[0], w[3]) for w in windows], [(1, (0, 0))])
        self.assertEqual(len(make_windows(train.drop(columns='target'), self.tok)), 2)

    def test_split(self):
        """Проверяет отсутствие общих переписок между выборками"""
        train = pd.read_csv(DATA / 'train.csv', dtype=str)
        val = pd.read_csv(DATA / 'val.csv', dtype=str)
        fit, dev = split_train(train, val)

        self.assertFalse(fit.payload.isin(dev.payload).any())
        self.assertFalse(pd.concat([fit, dev]).payload.isin(val.payload).any())
