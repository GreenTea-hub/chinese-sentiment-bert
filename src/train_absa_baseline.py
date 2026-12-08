# -*- coding: utf-8 -*-
"""ABSA 基线训练：TD-LSTM / ATAE-LSTM（开题报告 6.4 列出的基线方法）。

这两个模型只做「给定方面词后的极性判断」（SemEval SB2），不做方面抽取，
因此与 BERT 联合模型的对比口径是：都用 gold 方面词跨度，只比极性分类准确率。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe src/train_absa_baseline.py --model td_lstm --domain restaurant --fold 1
    .venv\\Scripts\\python.exe src/train_absa_baseline.py --model ata_lstm --domain all --fold 1 --device cuda
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    DATA_DIR,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    OUTPUT_DIR,
    SEED,
    TRAIN_BATCH_SIZE,
)
from data.dataset import read_jsonl  # noqa: E402
from train_absa import EN_BERT, MAX_SEQ_LEN, prepare_absa_dataset  # noqa: E402

MODEL_DIR = os.path.join(OUTPUT_DIR, "absa_baselines")
RESULT_JSON = os.path.join(OUTPUT_DIR, "..", "results", "absa", "baseline_accuracy.json")


class AspectClsDataset(Dataset):
    """把「一句多个方面的样本」展开成「一个方面一条」的分类样本。"""

    def __init__(self, samples):
        self.items = []
        for s in samples:
            for span, pol in zip(s.aspect_spans, s.aspect_polarities):
                if pol < 0:   # 未知极性不能作为训练/评测 target
                    continue
                self.items.append((s.input_ids, s.attention_mask, span, pol))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, mask, span, pol = self.items[i]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "span": torch.tensor(span, dtype=torch.long),
            "polarity": torch.tensor(pol, dtype=torch.long),
        }


def build_model(name, vocab_size):
    if name == "td_lstm":
        from models.td_lstm import TargetLSTM
        return TargetLSTM(vocab_size=vocab_size, num_labels=4)
    from models.ata_lstm import ATAELSTM
    return ATAELSTM(vocab_size=vocab_size, num_labels=4)


def train_one(model, train_ds, val_ds, epochs, lr, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE,
                              shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False)

    history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for b in train_loader:
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            span = b["span"].to(device)
            y = b["polarity"].to(device)
            opt.zero_grad()
            logits = model(ids, span, mask)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1

        model.eval()
        correct = cnt = 0
        with torch.no_grad():
            for b in val_loader:
                logits = model(b["input_ids"].to(device),
                               b["span"].to(device),
                               b["attention_mask"].to(device))
                pred = logits.argmax(dim=-1).cpu()
                correct += int((pred == b["polarity"]).sum())
                cnt += len(b["polarity"])
        acc = correct / cnt if cnt else 0.0
        history.append({"epoch": ep, "loss": round(total / n, 4),
                        "val_acc": round(acc, 4),
                        "epoch_sec": round(time.time() - t0, 1)})
        print(f"epoch {ep}/{epochs} | loss {total/n:.4f} | val_acc {acc:.4f} "
              f"| {history[-1]['epoch_sec']}s")
    return history


def run(model_name, domain, fold, epochs, lr, device, tokenizer):
    domain_dir = os.path.join(DATA_DIR, "processed", "semeval2014_full")
    train_items = read_jsonl(os.path.join(domain_dir, f"{domain}_fold{fold}_train.jsonl"))
    test_items = read_jsonl(os.path.join(domain_dir, f"{domain}_fold{fold}_test.jsonl"))

    def encode(items):
        samples = prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN)
        return AspectClsDataset(samples)

    train_ds, test_ds = encode(train_items), encode(test_items)
    vocab_size = tokenizer.vocab_size

    torch.manual_seed(SEED)
    model = build_model(model_name, vocab_size)
    history = train_one(model, train_ds, test_ds, epochs, lr, device)

    out_dir = os.path.join(MODEL_DIR, f"{model_name}_{domain}_fold{fold}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model": model_name,
                "domain": domain, "fold": fold, "vocab_size": vocab_size,
                "history": history}, os.path.join(out_dir, "ckpt.pt"))
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "domain": domain, "fold": fold,
                   "history": history, "lr": lr}, f, ensure_ascii=False, indent=2)

    return {"model": model_name, "domain": domain, "fold": fold,
            "n_train": len(train_ds), "n_test": len(test_ds),
            "val_acc": history[-1]["val_acc"],
            "sec_per_epoch": history[-1]["epoch_sec"]}


def main():
    parser = argparse.ArgumentParser(description="ABSA 基线训练（TD-LSTM / ATAE-LSTM）")
    parser.add_argument("--model", choices=["td_lstm", "ata_lstm"], required=True)
    parser.add_argument("--domain", choices=["restaurant", "laptop", "all"],
                        default="all")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    domains = ["restaurant", "laptop"] if args.domain == "all" else [args.domain]
    rows = []
    for d in domains:
        print(f"\n===== {args.model} / {d} / fold{args.fold} =====")
        rows.append(run(args.model, d, args.fold, args.epochs,
                        args.lr, device, tokenizer))

    result_path = os.path.abspath(RESULT_JSON)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    existing = []
    if os.path.exists(result_path):
        with open(result_path, encoding="utf-8") as f:
            existing = json.load(f)
    existing = [r for r in existing
                if not (r["model"] == args.model and r["fold"] == args.fold
                        and r["domain"] in domains)]
    existing.extend(rows)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    print("\n".join(f"{r['model']}/{r['domain']}/fold{r['fold']}: "
                    f"val_acc {r['val_acc']:.4f} ({r['n_test']} 个方面)"
                    for r in rows))
    print(f"结果: {result_path}")


if __name__ == "__main__":
    main()
