# -*- coding: utf-8 -*-
"""分类模型评测矩阵：对已训练权重逐组评测，产出测试集指标与混淆矩阵。

权重里只保存了训练损失与验证准确率，测试集指标必须重新推理得到，
因此本脚本承担"把 ckpt 变成可引用结果"的职责，产出：
    outputs/results/test_metrics.json   各 (模型, 数据集) 的 Acc / Macro-P / R / F1
    results/figures/cm_{model}_{dataset}.png  混淆矩阵（入库）

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/eval_matrix.py --datasets chnsenticorp
    .venv\\Scripts\\python.exe scripts/eval_matrix.py --datasets all --device cuda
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

METRICS_JSON = os.path.join(OUTPUT_DIR, "results", "test_metrics.json")
FIG_DIR = os.path.join(PROJECT_DIR, "results", "figures")
LABEL_NAMES = ["负面", "正面"]


def plot_cm(cm, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # 绘图失败不影响指标产出
        print(f"  跳过绘图: {e}")
        return None
    fig, ax = plt.subplots(figsize=(4, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    n = cm.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(n))
    ax.set_yticklabels(range(n))
    ax.set_xlabel("pred")
    ax.set_ylabel("gold")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def eval_one(model_name, dataset, device):
    from evaluate import build_model, predict_labels

    ckpt_path = os.path.join(OUTPUT_DIR, f"{model_name}_{dataset}.pt")
    if not os.path.exists(ckpt_path):
        print(f"  跳过 {model_name}/{dataset}：无权重")
        return None
    test_path = os.path.join(PROJECT_DIR, "data", "processed", dataset, "test.jsonl")
    items = read_jsonl(test_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(model_name, ckpt)
    preds = predict_labels(model, items, model_name, ckpt, device)
    y_true = [it["label_id"] for it in items]

    labels = sorted(set(y_true) | set(preds))
    res = evaluate_classification(y_true, preds, labels=labels)
    cm = get_confusion_matrix(y_true, preds, labels=labels)
    fig = plot_cm(cm, f"{model_name} / {dataset}",
                  os.path.join(FIG_DIR, f"cm_{model_name}_{dataset}.png"))
    res.update({"n_test": len(items), "confusion_matrix": cm.tolist(),
                "figure": os.path.relpath(fig, PROJECT_DIR) if fig else None})
    return res


def main():
    parser = argparse.ArgumentParser(description="分类评测矩阵")
    parser.add_argument("--models", default="textcnn,bilstm,bert")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    datasets = (["chnsenticorp", "weibo"] if args.datasets == "all"
                else [d.strip() for d in args.datasets.split(",")])

    out = {}
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, encoding="utf-8") as f:
            out = json.load(f)

    for ds in datasets:
        out.setdefault(ds, {})
        for m in models:
            print(f"评测 {m} / {ds} ...")
            r = eval_one(m, ds, device)
            if r:
                r["device"] = str(device)
                out[ds][m] = r
                print(f"  Acc {r['accuracy']:.4f} | Macro-F1 {r['macro_f1']:.4f}"
                      f" | n={r['n_test']}")

    os.makedirs(os.path.dirname(METRICS_JSON), exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n指标: {METRICS_JSON}")
    print(f"图:   {FIG_DIR}")


if __name__ == "__main__":
    main()
