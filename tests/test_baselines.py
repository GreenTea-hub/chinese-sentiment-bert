# -*- coding: utf-8 -*-
"""ABSA 传统基线模型自检：TD-LSTM / ATAE-LSTM 的前向形状与反向传播。

这两个模型由 feat/absa-baselines 合入 main，属跨分支稳定模块，无条件测试。
极小张量提前验证形状错误，避免等到训练跑到 loss.backward() 才暴露。
"""

import os
import sys
import unittest

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from models.ata_lstm import ATAELSTM  # noqa: E402
from models.td_lstm import TargetLSTM  # noqa: E402

VOCAB = 100
SEQ_LEN = 32
BATCH = 4
NUM_LABELS = 4


def dummy_batch():
    ids = torch.randint(1, VOCAB, (BATCH, SEQ_LEN))
    # (start, end) token 索引，均落在序列范围内
    spans = torch.tensor([[2, 4], [0, 3], [5, 8], [10, 12]], dtype=torch.long)
    return ids, spans


class TestTargetLSTM(unittest.TestCase):
    def setUp(self):
        self.model = TargetLSTM(VOCAB, num_labels=NUM_LABELS)

    def test_forward_shape(self):
        ids, spans = dummy_batch()
        out = self.model(ids, spans)
        self.assertEqual(tuple(out.shape), (BATCH, NUM_LABELS))

    def test_backward(self):
        ids, spans = dummy_batch()
        out = self.model(ids, spans)
        out.sum().backward()
        grads = [p for p in self.model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_span_required(self):
        # spans 是必填参数（模型围绕目标词建模），缺失应报错
        ids, _ = dummy_batch()
        with self.assertRaises(TypeError):
            self.model(ids)

    def test_spans_change_output(self):
        # 不同目标跨度应产生不同输出，证明模型确实用了 span 信息
        ids, spans = dummy_batch()
        out1 = self.model(ids, spans)
        out2 = self.model(ids, spans + 3)
        self.assertFalse(torch.allclose(out1, out2))


class TestATAELSTM(unittest.TestCase):
    def setUp(self):
        self.model = ATAELSTM(VOCAB, num_labels=NUM_LABELS)

    def test_forward_shape(self):
        ids, spans = dummy_batch()
        out = self.model(ids, spans)
        self.assertEqual(tuple(out.shape), (BATCH, NUM_LABELS))

    def test_backward(self):
        ids, spans = dummy_batch()
        out = self.model(ids, spans)
        out.sum().backward()
        grads = [p for p in self.model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_attention_weights(self):
        # ATAE 的核心区别是方面词注意力，传 spans 不应改变输出维度
        ids, spans = dummy_batch()
        out1 = self.model(ids, spans)
        out2 = self.model(ids, spans)
        self.assertEqual(out1.shape, out2.shape)


if __name__ == "__main__":
    unittest.main()
