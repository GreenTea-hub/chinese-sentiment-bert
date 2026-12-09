# -*- coding: utf-8 -*-
"""跨领域迁移验证（二）：酒店/微博评论训练的模型直接评京东商品评论。

京东数据集 DAMO_NLP/jd（Apache-2.0），45,009 训练 / 4,988 测试，
label 0=负面 / 1=正面，与内部标签约定一致，无需剔除样本。

与豆瓣（119 条弱标签）相比，京东测试集规模大、标注规范，能更可靠地
衡量分类模型在电商领域的泛化能力。

产出 results/transfer_jd.json。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/transfer_eval_jd.py --device cuda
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

JD_TEST = os.path.join(PROJECT_DIR, "data", "processed", "jd", "test.jsonl")
OUT = os.path.join(PROJECT_DIR, "results", "transfer_jd.json")
SOURCES = ["chnsenticorp", "weibo"]
MODELS = ["textcnn", "bilstm", "bert"]


def main():
    parser = argparse.ArgumentParser(description="京东跨域迁移评测")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    if not os.path.exists(JD_TEST):
        print("未找到京东测试数据，请先运行 scripts/prepare_jd.py")
        return 1

    from evaluate import build_model, predict_labels

    items = read_jsonl(JD_TEST)
    y_true = [it["label_id"] for it in items]
    print(f"京东测试集 {len(items)} 条，正类占比 "
          f"{sum(y_true) / len(y_true):.4f}")

    rows = []
    for src in SOURCES:
        for name in MODELS:
            path = os.path.join(OUTPUT_DIR, f"{name}_{src}.pt")
            if not os.path.exists(path):
                print(f"跳过 {name}/{src}：无权重")
                continue
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model = build_model(name, ckpt)
            preds = predict_labels(model, items, name, ckpt, device)
            metrics = evaluate_classification(y_true, preds, labels=[0, 1])
            cm = get_confusion_matrix(y_true, preds, labels=[0, 1])
            rows.append({
                "source_dataset": src, "model": name,
                "target_dataset": "jd",
                "n_test": len(items), "metrics": metrics,
                "confusion_matrix": cm.tolist(),
            })
            print(f"{name:8s}/{src:14s} Acc {metrics['accuracy']:.4f} "
                  f"Macro-F1 {metrics['macro_f1']:.4f}")

    out = {
        "target_dataset": "jd",
        "target_source": "https://modelscope.cn/datasets/DAMO_NLP/jd",
        "n_test": len(items),
        "device": str(device),
        "note": "源模型为二分类，京东标签 0/1 直接对应；无样本剔除",
        "results": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"结果: {os.path.relpath(OUT, PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
