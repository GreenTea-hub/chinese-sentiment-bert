# -*- coding: utf-8 -*-
"""评价指标的自检：正确性、边界与除零保护。

指标算错不会报错，只会让报告里的数字整体偏移，属于最难发现的错误类型。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from utils.metrics import evaluate_classification, get_confusion_matrix  # noqa: E402


class TestEvaluateClassification(unittest.TestCase):
    def test_perfect_prediction(self):
        y = [0, 1, 0, 1]
        r = evaluate_classification(y, y, labels=[0, 1])
        self.assertAlmostEqual(r["accuracy"], 1.0)
        self.assertAlmostEqual(r["macro_f1"], 1.0)
        self.assertAlmostEqual(r["macro_precision"], 1.0)
        self.assertAlmostEqual(r["macro_recall"], 1.0)

    def test_all_wrong(self):
        y_true = [0, 0, 1, 1]
        y_pred = [1, 1, 0, 0]
        r = evaluate_classification(y_true, y_pred, labels=[0, 1])
        self.assertAlmostEqual(r["accuracy"], 0.0)
        self.assertAlmostEqual(r["macro_f1"], 0.0)

    def test_half_correct(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 0]
        r = evaluate_classification(y_true, y_pred, labels=[0, 1])
        self.assertAlmostEqual(r["accuracy"], 0.5)
        self.assertAlmostEqual(r["macro_f1"], 0.5)

    def test_known_macro_f1(self):
        # 全部判为 1：类 1 的 P=0.75 / R=1.0 → F1=0.8571；类 0 的 P/R/F1 均为 0
        y_true = [0, 1, 1, 1]
        y_pred = [1, 1, 1, 1]
        r = evaluate_classification(y_true, y_pred, labels=[0, 1])
        self.assertAlmostEqual(r["accuracy"], 0.75)
        self.assertAlmostEqual(r["macro_f1"], (0 + 6 / 7) / 2, places=4)

    def test_missing_class_does_not_crash(self):
        # 某类在 y_true / y_pred 中完全缺失时不能除零
        r = evaluate_classification([0, 0], [0, 0], labels=[0, 1])
        self.assertAlmostEqual(r["accuracy"], 1.0)
        self.assertFalse(r["macro_f1"] != r["macro_f1"])  # 不是 NaN

    def test_keys_complete(self):
        r = evaluate_classification([0, 1], [1, 0], labels=[0, 1])
        for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            self.assertIn(k, r)


class TestConfusionMatrix(unittest.TestCase):
    def test_shape_and_sum(self):
        y_true = [0, 0, 1, 1, 2]
        y_pred = [0, 1, 1, 2, 2]
        cm = get_confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        self.assertEqual(cm.shape, (3, 3))
        self.assertEqual(int(cm.sum()), len(y_true))

    def test_diagonal_on_perfect(self):
        y = [0, 1, 2]
        cm = get_confusion_matrix(y, y, labels=[0, 1, 2])
        self.assertEqual(int(cm.trace()), 3)

    def test_offdiagonal_position(self):
        # gold=0, pred=1 应落在 [0][1]
        cm = get_confusion_matrix([0], [1], labels=[0, 1])
        self.assertEqual(int(cm[0][1]), 1)
        self.assertEqual(int(cm[1][0]), 0)


if __name__ == "__main__":
    unittest.main()
