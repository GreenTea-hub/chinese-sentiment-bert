# -*- coding: utf-8 -*-
"""训练曲线：从权重里的 history 直接出图，无需重新推理。

权重保存了每个 epoch 的 train_loss 与 val_acc，六组（3 模型 × 2 数据集）
都能零成本还原曲线，输出到 results/figures/curve_{model}_{dataset}.png（入库）。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/plot_curves.py
    .venv\\Scripts\\python.exe scripts/plot_curves.py --models bert --datasets all
"""

import argparse
import glob
import os
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import OUTPUT_DIR  # noqa: E402

FIG_DIR = os.path.join(PROJECT_DIR, "results", "figures")


def plot_one(model_name, dataset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = os.path.join(OUTPUT_DIR, f"{model_name}_{dataset}.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hist = ckpt.get("history") or []
    if not hist:
        return None
    epochs = [h["epoch"] for h in hist]
    losses = [h.get("train_loss") for h in hist]
    accs = [h.get("val_acc") for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(epochs, losses, marker="o", color="#c0392b")
    axes[0].set_title("train loss")
    axes[0].set_xlabel("epoch")
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, accs, marker="s", color="#2471a3")
    axes[1].set_title("val accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].grid(alpha=0.3)
    best = max(a for a in accs if a is not None) if any(accs) else None
    if best is not None:
        axes[1].axhline(best, ls="--", lw=0.8, color="gray")
        axes[1].annotate(f"best {best:.4f}", xy=(epochs[0], best),
                         xytext=(0, 4), textcoords="offset points", fontsize=8)
    fig.suptitle(f"{model_name} / {dataset}")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"curve_{model_name}_{dataset}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description="训练曲线出图")
    parser.add_argument("--models", default="textcnn,bilstm,bert")
    parser.add_argument("--datasets", default="all")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    datasets = (["chnsenticorp", "weibo"] if args.datasets == "all"
                else [d.strip() for d in args.datasets.split(",")])

    made = 0
    for ds in datasets:
        for m in models:
            out = plot_one(m, ds)
            if out:
                made += 1
                print(f"曲线: {os.path.relpath(out, PROJECT_DIR)}")
    print(f"\n共 {made} 张 -> {os.path.relpath(FIG_DIR, PROJECT_DIR)}")
    if not made:
        print("提示：未找到可用的权重，请先确认 outputs/ 下存在 {model}_{dataset}.pt")


if __name__ == "__main__":
    main()
