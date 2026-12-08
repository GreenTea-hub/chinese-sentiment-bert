# -*- coding: utf-8 -*-
"""ATAE-LSTM：方面感知注意力 LSTM（Wang et al., EMNLP 2016）。

用目标方面词的平均表示作为查询向量，对 BiLSTM 的隐状态做加性注意力，
再拼接目标表示与注意力池化表示做极性分类。相比 TD-LSTM 能聚焦与目标
相关的上下文词。

只做「给定目标后的极性判断」（SemEval SB2），不做方面抽取。
"""

import torch
import torch.nn as nn


class ATAELSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128,
                 num_labels=4, dropout=0.5, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim,
                                      padding_idx=padding_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True,
                            bidirectional=True)
        # 加性注意力：score = v^T tanh(W h + W_t q)
        self.w_h = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.w_t = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2 + embedding_dim, num_labels)

    def forward(self, input_ids, spans, attention_mask=None):
        """
        input_ids: (B, L)
        spans: (B, 2) token 跨度 [start, end)，end 为开区间
        """
        emb = self.embedding(input_ids)                  # (B, L, E)
        h, _ = self.lstm(emb)                            # (B, L, 2H)

        bsz, seq_len, _ = h.shape
        target = []
        for i in range(bsz):
            s = int(spans[i, 0].item())
            e = int(spans[i, 1].item())
            e = min(max(e, s + 1), seq_len)
            if e > s:
                target.append(emb[i, s:e].mean(dim=0))
            else:
                target.append(torch.zeros(emb.size(2), device=emb.device))
        q = torch.stack(target)                            # (B, E)

        scores = self.v(torch.tanh(self.w_h(h) + self.w_t(q).unsqueeze(1)))
        scores = scores.squeeze(-1)                        # (B, L)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (alpha * h).sum(dim=1)                    # (B, 2H)

        feat = torch.cat([pooled, q], dim=-1)
        return self.fc(self.dropout(feat))
