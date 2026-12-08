# -*- coding: utf-8 -*-
"""BERT 超参数网格（开题 7.2：学习率、batch size、训练轮数）。

在 ChnSentiCorp 上固定其他条件，逐项改动 lr / batch / epoch，比较测试集表现。
基线（lr 2e-5 / batch 16 / 3 epoch）直接复用已有权重，不重复训练。

产物：results/hparams_grid.{json,md}

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/hparam_grid.py --device cuda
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

DATASET = "chnsenticorp"
OUT_JSON = os.path.join(PROJECT_DIR, "results", "hparams_grid.json")
OUT_MD = os.path.join(PROJECT_DIR, "results", "hparams_grid.md")

# (标签, lr, batch, epochs, 是否复用已有基线权重)
CONFIGS = [
    ("base_lr2e-5_b16_e3", 2e-5, 16, 3, True),
    ("lr3e-5_b16_e3", 3e-5, 16, 3, False),
    ("lr1e-5_b16_e3", 1e-5, 16, 3, False),
    ("lr2e-5_b32_e3", 2e-5, 32, 3, False),
    ("lr2e-5_b16_e2", 2e-5, 16, 2, False),
    ("lr2e-5_b16_e5", 2e-5, 16, 5, False),
]


def run_env():
    env = os.environ.copy()
    env["HF_HOME"] = os.path.join(PROJECT_DIR, ".hf_cache")
    env["HF_HUB_OFFLINE"] = "1"
    return env


def evaluate(name, device):
    path = os.path.join(OUTPUT_DIR, f"{name}.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model("bert", ckpt)
    items = read_jsonl(os.path.join(PROJECT_DIR, "data", "processed",
                                    DATASET, "test.jsonl"))
    preds = predict_labels(model, items, "bert", ckpt, device)
    y_true = [it["label_id"] for it in items]
    return evaluate_classification(y_true, preds, labels=[0, 1])


def main():
    parser = argparse.ArgumentParser(description="BERT 超参数网格")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    rows = []
    for tag, lr, bs, ep, reuse in CONFIGS:
        name = f"bert_hp_{tag}"
        if reuse:
            name = f"bert_{DATASET}"   # 基线权重
        else:
            cmd = [sys.executable, os.path.join(PROJECT_DIR, "src", "train.py"),
                   "--model", "bert", "--dataset", DATASET,
                   "--lr", str(lr), "--batch-size", str(bs),
                   "--epochs", str(ep), "--out-name", name,
                   "--device", device]
            print(f"\n===== {tag}（lr={lr} batch={bs} epoch={ep}）=====")
            if subprocess.run(cmd, cwd=PROJECT_DIR, env=run_env()).returncode != 0:
                print(f"{tag} 训练失败，跳过")
                continue

        m = evaluate(name, device)
        if not m:
            continue
        rows.append({"tag": tag, "lr": lr, "batch_size": bs, "epochs": ep,
                     "ckpt": name, "accuracy": round(m["accuracy"], 4),
                     "macro_f1": round(m["macro_f1"], 4)})
        print(f"{tag}: Acc {m['accuracy']:.4f}  Macro-F1 {m['macro_f1']:.4f}")

    rows.sort(key=lambda r: -r["accuracy"])
    out = {"dataset": DATASET, "device": str(device), "n_test": 777,
           "note": "固定 seed=42，其余超参与基线一致；按 Accuracy 降序",
           "results": rows}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# BERT 超参数网格", "",
             f"数据集 {DATASET}（测试 777 条），固定 seed=42。", "",
             "| 配置 | lr | batch | epoch | Accuracy | Macro-F1 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['lr']:g} | {r['batch_size']} | "
                     f"{r['epochs']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n结果: {os.path.relpath(OUT_MD, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
