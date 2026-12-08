# -*- coding: utf-8 -*-
"""TD-LSTM：目标相关的 LSTM（Tang et al., COLING 2016）。

给定句子与方面词跨度，把句子拆成「上文 + 目标 + 下文」，分别用两个 LSTM
编码左右上下文，拼接末端隐状态后分类。是方面级情感分类的经典基线。

注意：TD-LSTM 只做「给定目标后的极性判断」（SemEval SB2），不做方面抽取。
"""

import torch
import torch.nn as nn


class TargetLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128,
                 num_labels=4, dropout=0.5, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim,
                                      padding_idx=padding_idx)
        self.left_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.right_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)
        self.hidden_dim = hidden_dim

    def _side(self, emb, lstm):
        """单个样本的一侧上下文 -> 末端隐状态；空序列返回零向量。"""
        if emb.shape[0] == 0:
            return torch.zeros(self.hidden_dim, device=emb.device)
        _, (h, _) = lstm(emb.unsqueeze(0))
        return h[-1][0]

    def forward(self, input_ids, spans, attention_mask=None):
        """
        input_ids: (B, L) 填充后的 token ids
        spans: (B, 2) token 跨度 [start, end)，end 为开区间
        """
        emb = self.embedding(input_ids)          # (B, L, E)
        max_len = emb.size(1)
        bsz = emb.size(0)

        left_h, right_h = [], []
        for i in range(bsz):
            s = int(spans[i, 0].item())
            e = int(spans[i, 1].item())
            s = max(0, min(s, max_len))
            e = max(s + 1, min(e, max_len))

            left = emb[i, :s]                     # 上文
            right = emb[i, e:]                    # 下文
            # 下文按原顺序编码；与 Tang et al. 一致地分别建模两侧
            left_h.append(self._side(left, self.left_lstm))
            right_h.append(self._side(right, self.right_lstm))

        feat = torch.cat([torch.stack(left_h), torch.stack(right_h)], dim=-1)
        return self.fc(self.dropout(feat))
