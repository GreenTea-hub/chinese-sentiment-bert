# -*- coding: utf-8 -*-
"""数据划分、统计与 JSONL 读写的自检。

划分一旦泄漏（同一句同时出现在 train 与 test），实验指标会整体虚高，
且从结果上看不出来。这里把"无重叠""可复现"钉死。
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from data.dataset import (  # noqa: E402
    dataset_stats,
    read_jsonl,
    train_val_test_split,
    write_jsonl,
)


def make_items(n):
    return [{"text": f"样本{i}", "label": "positive", "label_id": i % 2}
            for i in range(n)]


class TestSplit(unittest.TestCase):
    def test_sizes_match_ratios(self):
        train, val, test = train_val_test_split(make_items(100), (0.8, 0.1, 0.1))
        self.assertEqual(len(train), 80)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(test), 10)

    def test_no_overlap(self):
        items = make_items(50)
        train, val, test = train_val_test_split(items, (0.6, 0.2, 0.2))
        s_tr = {id(x) for x in train}
        s_va = {id(x) for x in val}
        s_te = {id(x) for x in test}
        self.assertEqual(s_tr & s_va, set())
        self.assertEqual(s_tr & s_te, set())
        self.assertEqual(s_va & s_te, set())

    def test_covers_all_items(self):
        items = make_items(37)
        train, val, test = train_val_test_split(items, (0.8, 0.1, 0.1))
        self.assertEqual(len(train) + len(val) + len(test), len(items))

    def test_reproducible_with_same_seed(self):
        items = make_items(30)
        a = train_val_test_split(items, seed=7)
        b = train_val_test_split(items, seed=7)
        self.assertEqual([x["text"] for x in a[0]], [x["text"] for x in b[0]])

    def test_different_seed_differs(self):
        items = make_items(30)
        a = train_val_test_split(items, seed=7)
        b = train_val_test_split(items, seed=8)
        self.assertNotEqual([x["text"] for x in a[0]], [x["text"] for x in b[0]])

    def test_input_not_mutated(self):
        items = make_items(10)
        before = [x["text"] for x in items]
        train_val_test_split(items)
        self.assertEqual([x["text"] for x in items], before)

    def test_bad_ratios_rejected(self):
        with self.assertRaises(AssertionError):
            train_val_test_split(make_items(10), (0.5, 0.2, 0.1))


class TestStats(unittest.TestCase):
    def test_counts(self):
        items = [{"text": "ab", "label_id": 1},
                 {"text": "abc", "label_id": 1},
                 {"text": "a", "label_id": 0}]
        s = dataset_stats(items, name="demo")
        self.assertEqual(s["name"], "demo")
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["label_distribution"]["positive"], 2)
        self.assertEqual(s["label_distribution"]["negative"], 1)

    def test_text_length(self):
        items = [{"text": "ab", "label_id": 1}, {"text": "abcd", "label_id": 0}]
        s = dataset_stats(items)
        self.assertEqual(s["text_len"]["min"], 2)
        self.assertEqual(s["text_len"]["max"], 4)
        self.assertAlmostEqual(s["text_len"]["avg"], 3.0)

    def test_empty(self):
        s = dataset_stats([])
        self.assertEqual(s["total"], 0)


class TestJsonl(unittest.TestCase):
    def test_roundtrip(self):
        items = [{"text": "中文,带标点", "label_id": 1},
                 {"text": "第二行", "label_id": 0}]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = os.path.join(d, "x.jsonl")
            write_jsonl(items, p)
            back = read_jsonl(p)
        self.assertEqual(back, items)

    def test_utf8_not_escaped(self):
        items = [{"text": "中文", "label_id": 1}]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = os.path.join(d, "x.jsonl")
            write_jsonl(items, p)
            with open(p, encoding="utf-8") as f:
                raw = f.read()
        self.assertIn("中文", raw)
        self.assertNotIn("\\u4e2d", raw)

    def test_skip_blank_lines(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = os.path.join(d, "x.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"a": 1}, ensure_ascii=False) + "\n\n")
                f.write(json.dumps({"a": 2}, ensure_ascii=False) + "\n")
            back = read_jsonl(p)
        self.assertEqual(len(back), 2)


if __name__ == "__main__":
    unittest.main()
