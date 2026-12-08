# -*- coding: utf-8 -*-
"""分类侧 BERT 消融实验。

四组配置，分别回答"预训练权重值多少 / 深层微调值多少 / 学习率敏感度"：

    base      基线：bert-base-chinese 全量微调（已有权重，不重训）
    freeze6   冻结编码器前 6 层，只微调后 6 层 + 分类头
    lr1e-5    学习率降到 1e-5
    scratch   不加载预训练权重，编码器随机初始化

只在 chnsenticorp 上跑全矩阵；weibo 仅复验一组（--dataset weibo --arm freeze6），
控制在单卡可承受的范围内。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/ablation_bert.py --dry-run
    .venv\\Scripts\\python.exe scripts/ablation_bert.py --dataset chnsenticorp --device cuda
    .venv\\Scripts\\python.exe scripts/ablation_bert.py --dataset weibo --arm freeze6
"""

import argparse
import json
import os
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import (  # noqa: E402
    DROPOUT,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    MAX_SEQ_LEN,
    NUM_EPOCHS,
    PRETRAINED_MODEL_NAME,
    SEED,
    TRAIN_BATCH_SIZE,
)
from data.dataset import read_jsonl  # noqa: E402
from train import load_split, make_ds, train_model  # noqa: E402
from utils.metrics import evaluate_classification  # noqa: E402

ABLATION_DIR = os.path.join(PROJECT_DIR, "outputs", "ablation")
RESULT_JSON = os.path.join(PROJECT_DIR, "results", "ablation_classifier.json")
ARMS = ["base", "freeze6", "lr1e-5", "scratch"]
ARM_DESC = {
    "base": "全量微调（基线）",
    "freeze6": "冻结编码器前 6 层",
    "lr1e-5": "学习率 1e-5",
    "scratch": "编码器随机初始化（无预训练）",
}


def build_model(arm):
    from models.bert_sentiment import BertSentiment

    model = BertSentiment(pretrained_name=PRETRAINED_MODEL_NAME, num_labels=2,
                          dropout=DROPOUT)
    if arm == "freeze6":
        for p in model.backbone.encoder.layer[:6].parameters():
            p.requires_grad = False
    elif arm == "scratch":
        from transformers import AutoModel
        model.backbone = AutoModel.from_config(model.config)  # 随机初始化
    return model


def encode(items, tokenizer):
    enc = tokenizer([it["text"] for it in items], padding="max_length",
                    truncation=True, max_length=MAX_SEQ_LEN,
                    return_tensors="pt")
    return enc["input_ids"].numpy().tolist()


@torch.no_grad()
def eval_test(model, items, label_to_idx, tokenizer, device):
    model.to(device)
    model.eval()
    ids = torch.tensor(encode(items, tokenizer), dtype=torch.long).to(device)
    mask = (ids != 0).long()
    preds, y_true = [], []
    for i in range(0, ids.size(0), EVAL_BATCH_SIZE):
        logits = model(ids[i:i + EVAL_BATCH_SIZE], mask[i:i + EVAL_BATCH_SIZE])
        preds.extend(logits.argmax(dim=1).cpu().tolist())
    # 标签以 label_id 为准：本项目的 label_to_idx 是 {0:0, 1:1}，键是整数，
    # 直接用字符串 label 去索引会 KeyError
    y_true = []
    for it in items:
        lid = it.get("label_id")
        if lid is None:
            lid = label_to_idx.get(it.get("label"))
        y_true.append(int(lid))
    return evaluate_classification(y_true, preds, labels=[0, 1])


def run_arm(arm, dataset, epochs, device, lr=None):
    from models.bert_sentiment import get_bert_tokenizer

    tokenizer = get_bert_tokenizer(PRETRAINED_MODEL_NAME)
    train, val, label_to_idx, num_labels = load_split(dataset)
    train_ds = make_ds(train, encode(train, tokenizer), label_to_idx)
    val_ds = make_ds(val, encode(val, tokenizer), label_to_idx)
    test_items = read_jsonl(os.path.join(PROJECT_DIR, "data", "processed",
                                         dataset, "test.jsonl"))

    model = build_model(arm)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if arm == "base":
        # 基线直接复用已有权重，不重训
        path = os.path.join(PROJECT_DIR, "outputs", f"bert_{dataset}.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        best_acc = ckpt.get("best_acc")
        history = ckpt.get("history") or []
        metrics = eval_test(model, test_items, label_to_idx, tokenizer, device)
    else:
        torch.manual_seed(SEED)
        use_lr = 1e-5 if arm == "lr1e-5" else (lr or LEARNING_RATE)
        best_state, best_acc, history = train_model(
            model, train_ds, val_ds, epochs=epochs, lr=use_lr,
            device=device, batch_size=TRAIN_BATCH_SIZE,
            eval_batch_size=EVAL_BATCH_SIZE)
        model.load_state_dict(best_state)
        metrics = eval_test(model, test_items, label_to_idx, tokenizer, device)
        out_dir = os.path.join(ABLATION_DIR, arm)
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"state_dict": best_state, "model": "bert",
                    "dataset": dataset, "arm": arm,
                    "num_labels": num_labels, "vocab": None,
                    "label_to_idx": label_to_idx, "max_len": MAX_SEQ_LEN,
                    "pretrained": PRETRAINED_MODEL_NAME,
                    "history": history, "best_acc": best_acc},
                   os.path.join(out_dir, f"bert_{dataset}.pt"))

    return {
        "arm": arm, "desc": ARM_DESC[arm], "dataset": dataset,
        "epochs": epochs, "lr": 1e-5 if arm == "lr1e-5" else (lr or LEARNING_RATE),
        "device": str(device),
        "trainable_params_m": round(n_train_params / 1e6, 2),
        "best_val_acc": round(best_acc, 4) if best_acc else None,
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "history_epochs": len(history),
    }


def save(records):
    os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    lines = ["# 分类侧 BERT 消融", "",
             "| 配置 | 说明 | 可训练参数 | 测试 Acc | 测试 Macro-F1 |",
             "| --- | --- | --- | --- | --- |"]
    for r in records:
        lines.append(f"| {r['arm']} | {r['desc']} | {r['trainable_params_m']}M | "
                     f"{r['test_accuracy']:.4f} | {r['test_macro_f1']:.4f} |")
    md = RESULT_JSON.replace(".json", ".md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="分类侧 BERT 消融")
    parser.add_argument("--dataset", choices=["chnsenticorp", "weibo"],
                        default="chnsenticorp")
    parser.add_argument("--arm", default="all",
                        help="all / base / freeze6 / lr1e-5 / scratch")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的配置，不训练")
    args = parser.parse_args()

    arms = ARMS if args.arm == "all" else [args.arm]
    device = args.device
    if not args.dry_run and device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    if args.dry_run:
        print(f"数据集 {args.dataset} | epochs {args.epochs} | device {args.device}")
        for a in arms:
            print(f"  - {a:<8} {ARM_DESC[a]}"
                  + ("（复用已有权重）" if a == "base" else "（需训练）"))
        print(f"\n预估：{sum(1 for a in arms if a != 'base')} 组训练 × "
              f"{args.epochs} epoch，每组输出到 outputs/ablation/<arm>/")
        return

    records = []
    if os.path.exists(RESULT_JSON):
        with open(RESULT_JSON, encoding="utf-8") as f:
            records = [r for r in json.load(f)
                       if not (r["dataset"] == args.dataset and r["arm"] in arms)]

    for a in arms:
        print(f"\n===== {args.dataset} / {a} : {ARM_DESC[a]} =====")
        records.append(run_arm(a, args.dataset, args.epochs, device))
    records.sort(key=lambda r: (r["dataset"], ARMS.index(r["arm"])))
    save(records)


if __name__ == "__main__":
    main()
