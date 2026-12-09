# -*- coding: utf-8 -*-
"""有无方面信息消融（开题七·2 / 进展五明确承诺的实验）。

单一变量实验：同一批数据（gold 方面词 + 极性）、同一模型结构（ATAE-LSTM），
唯一差别是目标词向量 q 是否包含方面信息——
  with_aspect   : q = gold 方面词的平均嵌入（标准 ATAE-LSTM，aspect-aware）
  without_aspect: q = 全零向量（attention 无目标引导，最终特征不含目标，
                   aspect-agnostic）

ATAE-LSTM 中 q 既作注意力查询、又拼进最终特征，因此置零即完整移除方面信息，
是干净的单一变量对照。5 折 × 2 域 × 2 配置，在 gold 方面词上评极性准确率
（SemEval SB2 口径，与 baseline_accuracy.json 一致）。

用法：.venv\\Scripts\\python.exe scripts/aspect_info_ablation.py --device cuda
"""

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import DATA_DIR, EVAL_BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, SEED, TRAIN_BATCH_SIZE  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from models.ata_lstm import ATAELSTM  # noqa: E402
from train_absa import EN_BERT, MAX_SEQ_LEN, prepare_absa_dataset  # noqa: E402

RESULT = os.path.join(PROJECT_DIR, "results", "absa", "aspect_info_ablation.json")


class ATAELSTMAblation(ATAELSTM):
    """加 with_aspect 开关的 ATAE-LSTM；关闭时 q 置零，移除全部方面信息。"""

    def __init__(self, *args, with_aspect=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.with_aspect = with_aspect

    def forward(self, input_ids, spans, attention_mask=None):
        emb = self.embedding(input_ids)
        h, _ = self.lstm(emb)
        bsz, seq_len, _ = h.shape
        target = []
        for i in range(bsz):
            s = int(spans[i, 0].item())
            e = int(spans[i, 1].item())
            e = min(max(e, s + 1), seq_len)
            if self.with_aspect and e > s:
                target.append(emb[i, s:e].mean(dim=0))
            else:
                target.append(torch.zeros(emb.size(2), device=emb.device))
        q = torch.stack(target)
        scores = self.v(torch.tanh(self.w_h(h) + self.w_t(q).unsqueeze(1)))
        scores = scores.squeeze(-1)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (alpha * h).sum(dim=1)
        feat = torch.cat([pooled, q], dim=-1)
        return self.fc(self.dropout(feat))


def build_dataset(items, tokenizer):
    """展开成「一个方面一条」样本，与 train_absa_baseline 同口径。"""
    samples = prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN)
    rows = []
    for s in samples:
        for span, pol in zip(s.aspect_spans, s.aspect_polarities):
            if pol < 0:
                continue
            rows.append((s.input_ids, s.attention_mask, span, pol))
    return rows


def batches(rows, bs, shuffle=False):
    idx = list(range(len(rows)))
    if shuffle:
        import random
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i:i + bs]]
        ids = torch.tensor([r[0] for r in chunk], dtype=torch.long)
        mask = torch.tensor([r[1] for r in chunk], dtype=torch.long)
        span = torch.tensor([r[2] for r in chunk], dtype=torch.long)
        pol = torch.tensor([r[3] for r in chunk], dtype=torch.long)
        yield ids, mask, span, pol


def run(domain, fold, with_aspect, device, tokenizer, epochs, lr):
    torch.manual_seed(SEED)
    base = os.path.join(DATA_DIR, "processed", "semeval2014_full")
    train = read_jsonl(os.path.join(base, f"{domain}_fold{fold}_train.jsonl"))
    test = read_jsonl(os.path.join(base, f"{domain}_fold{fold}_test.jsonl"))
    tr_rows, te_rows = build_dataset(train, tokenizer), build_dataset(test, tokenizer)

    model = ATAELSTMAblation(vocab_size=tokenizer.vocab_size, num_labels=4,
                             with_aspect=with_aspect).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        for ids, mask, span, pol in batches(tr_rows, TRAIN_BATCH_SIZE, shuffle=True):
            ids, mask, span, pol = ids.to(device), mask.to(device), span.to(device), pol.to(device)
            opt.zero_grad()
            loss = loss_fn(model(ids, span, mask), pol)
            loss.backward()
            opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for ids, mask, span, pol in batches(te_rows, EVAL_BATCH_SIZE):
            pred = model(ids.to(device), span.to(device), mask.to(device)).argmax(-1).cpu()
            correct += int((pred == pol).sum())
            total += len(pol)
    return correct / total if total else 0.0, total


def main():
    parser = argparse.ArgumentParser(description="有无方面信息消融")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)

    rows = []
    for domain in ("restaurant", "laptop"):
        for with_aspect in (True, False):
            accs = []
            n_test = 0
            for fold in range(1, 6):
                t0 = time.time()
                acc, n = run(domain, fold, with_aspect, device, tokenizer,
                             args.epochs, args.lr)
                accs.append(acc)
                n_test = n
                print(f"{domain:11s} {'有' if with_aspect else '无'}方面 fold{fold}: "
                      f"{acc:.4f} ({time.time()-t0:.0f}s)")
            rows.append({"domain": domain,
                         "with_aspect": with_aspect,
                         "n_test_each_fold": n_test,
                         "folds": [round(a, 4) for a in accs],
                         "mean": round(statistics.mean(accs), 4),
                         "std": round(statistics.stdev(accs), 4)})

    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n=== 汇总 ===")
    for r in rows:
        print(f"{r['domain']:11s} {'有' if r['with_aspect'] else '无'}方面: "
              f"{r['mean']:.4f} ± {r['std']:.4f}")
    print(f"结果: {RESULT}")


if __name__ == "__main__":
    main()
