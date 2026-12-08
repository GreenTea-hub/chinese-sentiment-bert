# -*- coding: utf-8 -*-
"""模型结构自检：前向形状、掩码兼容、参数量合理性。

形状错误通常要等到训练跑到 loss.backward() 才暴露，这里用极小张量提前验证。
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from models.bilstm import BiLSTM  # noqa: E402
from models.textcnn import TextCNN  # noqa: E402

VOCAB = 100
MAX_LEN = 32
BATCH = 4


def dummy_batch(seq_len=MAX_LEN):
    ids = torch.randint(1, VOCAB, (BATCH, seq_len))
    mask = torch.ones_like(ids)
    # 模拟 padding：后半段置 0
    ids[:, seq_len // 2:] = 0
    mask[:, seq_len // 2:] = 0
    return ids, mask


class TestTextCNN(unittest.TestCase):
    def setUp(self):
        self.model = TextCNN(vocab_size=VOCAB, num_labels=2, max_len=MAX_LEN)

    def test_output_shape(self):
        ids, mask = dummy_batch()
        out = self.model(ids, mask)
        self.assertEqual(tuple(out.shape), (BATCH, 2))

    def test_mask_optional(self):
        ids, _ = dummy_batch()
        out = self.model(ids)
        self.assertEqual(tuple(out.shape), (BATCH, 2))

    def test_single_sample(self):
        out = self.model(torch.randint(1, VOCAB, (1, MAX_LEN)))
        self.assertEqual(tuple(out.shape), (1, 2))

    def test_num_labels_configurable(self):
        m = TextCNN(vocab_size=VOCAB, num_labels=3, max_len=MAX_LEN)
        out = m(torch.randint(1, VOCAB, (2, MAX_LEN)))
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_params_positive(self):
        self.assertGreater(sum(p.numel() for p in self.model.parameters()), 0)

    def test_backward_runs(self):
        ids, mask = dummy_batch()
        loss = self.model(ids, mask).sum()
        loss.backward()
        grads = [p.grad is not None for p in self.model.parameters()
                 if p.requires_grad]
        self.assertTrue(all(grads))


class TestBiLSTM(unittest.TestCase):
    def setUp(self):
        self.model = BiLSTM(vocab_size=VOCAB, num_labels=2, max_len=MAX_LEN)

    def test_output_shape(self):
        ids, mask = dummy_batch()
        out = self.model(ids, mask)
        self.assertEqual(tuple(out.shape), (BATCH, 2))

    def test_with_explicit_lengths(self):
        ids, mask = dummy_batch()
        lengths = mask.sum(dim=1)
        out = self.model(ids, mask, lengths=lengths)
        self.assertEqual(tuple(out.shape), (BATCH, 2))

    def test_all_padding_does_not_crash(self):
        # 极端情况：整条都是 padding，lengths 被 clamp 到 1
        ids = torch.zeros((2, MAX_LEN), dtype=torch.long)
        mask = torch.zeros((2, MAX_LEN), dtype=torch.long)
        out = self.model(ids, mask)
        self.assertEqual(tuple(out.shape), (2, 2))

    def test_num_labels_configurable(self):
        m = BiLSTM(vocab_size=VOCAB, num_labels=3, max_len=MAX_LEN)
        out = m(*dummy_batch())
        self.assertEqual(tuple(out.shape), (BATCH, 3))

    def test_params_positive(self):
        self.assertGreater(sum(p.numel() for p in self.model.parameters()), 0)


class TestModelComparison(unittest.TestCase):
    def test_bilstm_has_more_params_than_textcnn(self):
        # 两者容量关系应当稳定，若反转说明结构被改坏了
        cnn = TextCNN(vocab_size=VOCAB, num_labels=2, max_len=MAX_LEN)
        lstm = BiLSTM(vocab_size=VOCAB, num_labels=2, max_len=MAX_LEN)
        self.assertGreater(sum(p.numel() for p in lstm.parameters()),
                           sum(p.numel() for p in cnn.parameters()))

    def test_outputs_are_logits_not_probs(self):
        # 未过 softmax：行和不应恒为 1
        m = TextCNN(vocab_size=VOCAB, num_labels=2, max_len=MAX_LEN)
        out = m(*dummy_batch())
        row_sums = out.sum(dim=1)
        self.assertFalse(torch.allclose(row_sums, torch.ones_like(row_sums)))


if __name__ == "__main__":
    unittest.main()
