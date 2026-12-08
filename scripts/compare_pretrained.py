# -*- coding: utf-8 -*-
"""中文预训练模型对比：bert-base-chinese vs chinese-roberta-wwm-ext。

开题报告 6.3 与进展报告「后续实验」都要求比较不同中文预训练模型。
HF 官方不可达，模型通过 hf-mirror 直链下载到本地 .hf_cache/manual/。

流程：用相同超参微调第二个模型 -> 在同一测试集评测 -> 与基线对比并落盘。
产物：results/pretrain_compare.{json,md}

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/compare_pretrained.py \\
        --model-dir .hf_cache/manual/hfl/chinese-roberta-wwm-ext --device cuda
"""

import argparse
import json
import os
import subprocess
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import OUTPUT_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from evaluate import build_model, predict_labels  # noqa: E402
from utils.metrics import evaluate_classification  # noqa: E402

METRICS_JSON = os.path.join(OUTPUT_DIR, "results", "test_metrics.json")
OUT_JSON = os.path.join(PROJECT_DIR, "results", "pretrain_compare.json")
OUT_MD = os.path.join(PROJECT_DIR, "results", "pretrain_compare.md")


def run_env():
    env = os.environ.copy()
    env["HF_HOME"] = os.path.join(PROJECT_DIR, ".hf_cache")
    env["HF_HUB_OFFLINE"] = "1"
    return env


def evaluate_ckpt(name, device):
    path = os.path.join(OUTPUT_DIR, f"{name}.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model("bert", ckpt)
    items = read_jsonl(os.path.join(PROJECT_DIR, "data", "processed",
                                    "chnsenticorp", "test.jsonl"))
    preds = predict_labels(model, items, "bert", ckpt, device)
    y_true = [it["label_id"] for it in items]
    return evaluate_classification(y_true, preds, labels=[0, 1])


def main():
    parser = argparse.ArgumentParser(description="中文预训练模型对比")
    parser.add_argument("--model-dir", required=True,
                        help="第二个预训练模型的本地路径")
    parser.add_argument("--dataset", default="chnsenticorp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        print(f"未找到模型目录: {args.model_dir}")
        return 1

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    out_name = f"bert_roberta_{args.dataset}"
    cmd = [sys.executable, os.path.join(PROJECT_DIR, "src", "train.py"),
           "--model", "bert", "--dataset", args.dataset,
           "--pretrained", os.path.abspath(args.model_dir),
           "--out-name", out_name, "--epochs", str(args.epochs),
           "--device", device]
    print("训练第二个模型:", " ".join(cmd[1:]))
    if subprocess.run(cmd, cwd=PROJECT_DIR, env=run_env()).returncode != 0:
        print("训练失败")
        return 1

    print("\n评测第二个模型 ...")
    new_metrics = evaluate_ckpt(out_name, device)
    if not new_metrics:
        print("评测失败：未找到权重")
        return 1

    base_metrics = None
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, encoding="utf-8") as f:
            base_metrics = (json.load(f).get(args.dataset) or {}).get("bert")
    if not base_metrics:
        base_metrics = evaluate_ckpt(f"bert_{args.dataset}", device)

    rows = [
        {"name": "bert-base-chinese", "accuracy": base_metrics["accuracy"],
         "macro_f1": base_metrics["macro_f1"],
         "source": "https://huggingface.co/bert-base-chinese"},
        {"name": "chinese-roberta-wwm-ext",
         "accuracy": new_metrics["accuracy"],
         "macro_f1": new_metrics["macro_f1"],
         "source": args.model_dir},
    ]
    out = {
        "dataset": args.dataset,
        "device": str(device),
        "epochs": args.epochs,
        "models": rows,
        "delta_accuracy": round(rows[1]["accuracy"] - rows[0]["accuracy"], 4),
        "delta_macro_f1": round(rows[1]["macro_f1"] - rows[0]["macro_f1"], 4),
        "note": "相同超参（lr 2e-5 / batch 16 / 3 epoch / max_len 128），同一测试集",
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 中文预训练模型对比", "",
             f"数据集 {args.dataset} | 相同超参 | {args.epochs} epoch", "",
             "| 模型 | Accuracy | Macro-F1 |", "| --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    lines += ["",
              f"RoBERTa 相对 BERT：Accuracy {out['delta_accuracy']:+.4f}，"
              f"Macro-F1 {out['delta_macro_f1']:+.4f}"]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
