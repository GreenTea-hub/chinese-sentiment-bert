# -*- coding: utf-8 -*-
"""文本清洗与标签规整的自检。

清洗是数据入库的第一道关口，标签规整是标签体系唯一入口；两者出错会污染
全部下游实验，且不会报错。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from data.preprocess import (  # noqa: E402
    clean_text,
    is_valid_text,
    normalize_label,
    tokenize,
)


class TestCleanText(unittest.TestCase):
    def test_strip_whitespace(self):
        self.assertEqual(clean_text("  这家店很好  "), "这家店很好")

    def test_collapse_inner_whitespace(self):
        self.assertEqual(clean_text("很好\t\t但是\n太贵"), "很好 但是 太贵")

    def test_fullwidth_punctuation(self):
        self.assertEqual(clean_text("很好，但是贵。"), "很好,但是贵.")
        self.assertEqual(clean_text("真的吗？"), "真的吗?")

    def test_quotes_normalized(self):
        self.assertEqual(clean_text("他说“不错”"), '他说"不错"')

    def test_non_str_input(self):
        # 上游若传数字不应直接抛异常
        self.assertEqual(clean_text(123), "123")

    def test_empty(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   "), "")

    def test_idempotent(self):
        s = "  很好， 但是贵！ "
        self.assertEqual(clean_text(clean_text(s)), clean_text(s))


class TestIsValidText(unittest.TestCase):
    def test_threshold(self):
        self.assertTrue(is_valid_text("不错", min_len=2))
        self.assertFalse(is_valid_text("好", min_len=2))

    def test_blank_rejected(self):
        self.assertFalse(is_valid_text("     "))
        self.assertFalse(is_valid_text(""))

    def test_whitespace_not_counted(self):
        # 两侧空白不应被算进长度："  a  " 经 strip 后只剩 1 个字符
        self.assertFalse(is_valid_text("  a  ", min_len=2))
        self.assertTrue(is_valid_text("  ab  ", min_len=2))


class TestNormalizeLabel(unittest.TestCase):
    def test_int_labels(self):
        self.assertEqual(normalize_label(0), ("negative", 0))
        self.assertEqual(normalize_label(1), ("positive", 1))
        self.assertEqual(normalize_label(2), ("neutral", 2))

    def test_string_labels(self):
        self.assertEqual(normalize_label("positive"), ("positive", 1))
        self.assertEqual(normalize_label("NEGATIVE"), ("negative", 0))
        self.assertEqual(normalize_label(" neutral "), ("neutral", 2))

    def test_float_labels(self):
        # weibo 数据里标签常为 1.0 / 2.0 这类浮点
        self.assertEqual(normalize_label(1.0), ("positive", 1))
        self.assertEqual(normalize_label("1.0"), ("positive", 1))
        self.assertEqual(normalize_label(2.0), ("neutral", 2))

    def test_invalid_raises(self):
        with self.assertRaises(ValueError):
            normalize_label(9)
        with self.assertRaises(ValueError):
            normalize_label("unknown")

    def test_roundtrip_consistency(self):
        # 文本标签与数值标签必须映射到同一个 id
        for text, num in (("negative", 0), ("positive", 1), ("neutral", 2)):
            self.assertEqual(normalize_label(text)[1], normalize_label(num)[1])


class TestTokenize(unittest.TestCase):
    def test_returns_list_of_str(self):
        toks = tokenize("这家店很好吃")
        self.assertIsInstance(toks, list)
        self.assertTrue(all(isinstance(t, str) for t in toks))
        self.assertGreater(len(toks), 0)

    def test_no_blank_tokens(self):
        for t in tokenize("很好 但是 贵"):
            self.assertTrue(t.strip())

    def test_empty_input(self):
        self.assertEqual(tokenize(""), [])


if __name__ == "__main__":
    unittest.main()
