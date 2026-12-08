# -*- coding: utf-8 -*-
"""跨领域迁移验证：酒店评论（ChnSentiCorp）训练的模型直接用于豆瓣影评。

豆瓣 119 条为星级弱标签（103 正 / 10 负 / 6 中）。分类模型是二分类，
中性样本无法映射，评测时剔除并单独说明，避免把中性硬塞进正/负。

产出 results/transfer_douban.json —— 供报告做跨领域泛化分析。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/transfer_eval.py --device cuda
    .venv\\Scripts\\python.exe scripts/transfer_eval.py --device cpu --model textcnn
"""

import argparse
import json
import os
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import OUTPUT_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from utils.metrics import evaluate_classification, get_confusion_matrix  # noqa: E402

DOUBAN = os.path.join(PROJECT_DIR, "data", "processed", "douban", "douban.jsonl")
SRC_DATASET = "chnsenticorp"
OUT = os.path.join(PROJECT_DIR, "results", "transfer_douban.json")


def main():
    parser = argparse.ArgumentParser(description="跨领域迁移验证")
    parser.add_argument("--model", default="bert", choices=["textcnn", "bilstm", "bert"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--src", default=SRC_DATASET, help="源领域数据集名")
    args = parser.parse_args()

    from evaluate import build_model, predict_labels

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    items = read_jsonl(DOUBAN)
    binary = [it for it in items if it.get("label_id") in (0, 1)]
    neutral = len(items) - len(binary)
    print(f"豆瓣共 {len(items)} 条，二分类可用 {len(binary)} 条"
          f"（剔除中性 {neutral} 条）")

    ckpt_path = os.path.join(OUTPUT_DIR, f"{args.model}_{args.src}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(args.model, ckpt)
    preds = predict_labels(model, binary, args.model, ckpt, device)
    y_true = [it["label_id"] for it in binary]

    res = evaluate_classification(y_true, preds, labels=[0, 1])
    cm = get_confusion_matrix(y_true, preds, labels=[0, 1])
    # 负类只有 10 条，单类准确率比宏平均更能说明问题
    neg_recall = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 0) / max(
        sum(1 for t in y_true if t == 0), 1)

    out = {
        "source_dataset": args.src,
        "target_dataset": "douban",
        "model": args.model,
        "device": str(device),
        "n_total": len(items),
        "n_binary": len(binary),
        "n_neutral_excluded": neutral,
        "metrics": res,
        "negative_recall": round(neg_recall, 4),
        "confusion_matrix": cm.tolist(),
        "label_note": "豆瓣为星级弱标签；中性样本因源模型二分类被剔除",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Acc {res['accuracy']:.4f} | Macro-F1 {res['macro_f1']:.4f}"
          f" | 负类召回 {neg_recall:.4f}")
    print(f"结果: {OUT}")


if __name__ == "__main__":
    main()
