# -*- coding: utf-8 -*-
"""中文预训练模型对比（支持任意多个模型）。

开题报告 6.3 计划比较 bert-base-chinese、BERT-wwm、RoBERTa-wwm-ext 三个模型。
HF 官方不可达、镜像 API 有速率限制，模型统一用 hf-mirror 直链下载到
`.hf_cache/manual/<org>/<model>/`，离线加载。

流程：同一份数据与超参依次微调每个模型 -> 同一测试集评测 -> 汇总表。
产物：results/pretrain_compare.{json,md}

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/compare_pretrained.py \\
        --extra chinese-roberta-wwm-ext=.hf_cache/manual/hfl/chinese-roberta-wwm-ext \\
        --extra chinese-bert-wwm-ext=.hf_cache/manual/hfl/chinese-bert-wwm-ext \\
        --device cuda
"""

import argparse
import json
import os
import re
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


def slug(name):
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_")


def run_env():
    env = os.environ.copy()
    env["HF_HOME"] = os.path.join(PROJECT_DIR, ".hf_cache")
    env["HF_HUB_OFFLINE"] = "1"
    return env


def evaluate_ckpt(name, dataset, device):
    path = os.path.join(OUTPUT_DIR, f"{name}.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model("bert", ckpt)
    items = read_jsonl(os.path.join(PROJECT_DIR, "data", "processed",
                                    dataset, "test.jsonl"))
    preds = predict_labels(model, items, "bert", ckpt, device)
    y_true = [it["label_id"] for it in items]
    return evaluate_classification(y_true, preds, labels=[0, 1])


def parse_extras(values):
    out = []
    for v in values or []:
        if "=" not in v:
            raise SystemExit(f"--extra 需要 NAME=PATH 形式，收到：{v}")
        name, path = v.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def main():
    parser = argparse.ArgumentParser(description="中文预训练模型对比")
    parser.add_argument("--extra", action="append", default=[],
                        metavar="NAME=PATH",
                        help="待比较的预训练模型名与本地路径，可重复")
    parser.add_argument("--dataset", default="chnsenticorp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--reuse", action="store_true",
                        help="已存在权重时跳过训练，只重新评测")
    args = parser.parse_args()

    extras = parse_extras(args.extra)
    if not extras:
        parser.error("至少提供一个 --extra NAME=PATH")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    base_metrics = None
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, encoding="utf-8") as f:
            base_metrics = (json.load(f).get(args.dataset) or {}).get("bert")
    if not base_metrics:
        base_metrics = evaluate_ckpt(f"bert_{args.dataset}", args.dataset, device)
    if not base_metrics:
        print("缺少基线 bert 指标，先跑 scripts/eval_matrix.py")
        return 1

    rows = [{
        "name": "bert-base-chinese",
        "accuracy": base_metrics["accuracy"],
        "macro_f1": base_metrics["macro_f1"],
        "ckpt": f"bert_{args.dataset}",
        "trained_this_run": False,
    }]

    for name, path in extras:
        if not os.path.isdir(path):
            print(f"[跳过] {name}：路径不存在 {path}")
            continue
        ckpt_name = f"bert_{slug(name)}_{args.dataset}"
        ckpt_path = os.path.join(OUTPUT_DIR, f"{ckpt_name}.pt")

        if args.reuse and os.path.exists(ckpt_path):
            print(f"[复用] {name} 已有权重，跳过训练")
        else:
            cmd = [sys.executable, os.path.join(PROJECT_DIR, "src", "train.py"),
                   "--model", "bert", "--dataset", args.dataset,
                   "--pretrained", os.path.abspath(path),
                   "--out-name", ckpt_name, "--epochs", str(args.epochs),
                   "--device", device]
            print(f"\n[训练] {name}")
            if subprocess.run(cmd, cwd=PROJECT_DIR, env=run_env()).returncode != 0:
                print(f"[失败] {name} 训练未完成，跳过")
                continue

        metrics = evaluate_ckpt(ckpt_name, args.dataset, device)
        if not metrics:
            print(f"[失败] {name} 评测未取到权重")
            continue
        rows.append({
            "name": name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "ckpt": ckpt_name,
            "trained_this_run": not (args.reuse and os.path.exists(ckpt_path)),
        })

    base = rows[0]
    for r in rows[1:]:
        r["delta_accuracy"] = round(r["accuracy"] - base["accuracy"], 4)
        r["delta_macro_f1"] = round(r["macro_f1"] - base["macro_f1"], 4)

    out = {
        "dataset": args.dataset,
        "device": str(device),
        "epochs": args.epochs,
        "models": rows,
        "note": "相同超参（lr 2e-5 / batch 16 / 3 epoch / max_len 128），同一测试集",
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 中文预训练模型对比", "",
             f"数据集 {args.dataset} | 相同超参 | {args.epochs} epoch", "",
             "| 模型 | Accuracy | Macro-F1 | 相对基线 Acc |",
             "| --- | --- | --- | --- |"]
    for r in rows:
        d = "—" if "delta_accuracy" not in r else f"{r['delta_accuracy']:+.4f}"
        lines.append(f"| {r['name']} | {r['accuracy']:.4f} | "
                     f"{r['macro_f1']:.4f} | {d} |")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
