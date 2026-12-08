# -*- coding: utf-8 -*-
"""PR 曲线：开题报告 7.2 要求的可视化之一，此前只做了混淆矩阵与训练曲线。

对二分类正类（label_id=1）计算精确率-召回率曲线与平均精度（AP），
产物写入 results/figures/pr_{model}_{dataset}.png 与 results/pr_curves.json。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/plot_pr_curve.py --dataset chnsenticorp
    .venv\\Scripts\\python.exe scripts/plot_pr_curve.py --dataset all --device cuda
"""

import argparse
import json
import os
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import EVAL_BATCH_SIZE, MAX_SEQ_LEN, OUTPUT_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from evaluate import build_model  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

FIG_DIR = os.path.join(PROJECT_DIR, "results", "figures")
OUT_JSON = os.path.join(PROJECT_DIR, "results", "pr_curves.json")
DATASETS = ["chnsenticorp", "weibo"]
MODELS = ["textcnn", "bilstm", "bert"]


def encode(items, model_name, ckpt, tokenizer=None):
    """返回 (ids, mask)，分类模型共用。"""
    max_len = ckpt["max_len"] or MAX_SEQ_LEN
    if model_name == "bert":
        enc = tokenizer([it["text"] for it in items], padding="max_length",
                        truncation=True, max_length=max_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    import jieba

    vocab = ckpt["vocab"]
    rows = []
    for it in items:
        ids = [vocab.get(w, 1) for w in jieba.lcut(it["text"])][:max_len]
        ids = ids + [0] * (max_len - len(ids))
        rows.append(ids)
    ids = torch.tensor(rows, dtype=torch.long)
    return ids, (ids != 0).long()


@torch.no_grad()
def positive_scores(model, items, model_name, ckpt, tokenizer, device):
    model.eval()
    scores = []
    for i in range(0, len(items), EVAL_BATCH_SIZE):
        chunk = items[i:i + EVAL_BATCH_SIZE]
        ids, mask = encode(chunk, model_name, ckpt, tokenizer)
        logits = model(ids.to(device), mask.to(device))
        probs = torch.softmax(logits, dim=1)[:, 1]
        scores.extend(probs.cpu().tolist())
    return scores


def plot_pr(precision, recall, ap, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(recall, precision, color="#2f6feb", lw=1.8,
            label=f"AP = {ap:.4f}")
    ax.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_one(model_name, dataset, device):
    ckpt_path = os.path.join(OUTPUT_DIR, f"{model_name}_{dataset}.pt")
    if not os.path.exists(ckpt_path):
        print(f"跳过 {model_name}/{dataset}：无权重")
        return None

    items = read_jsonl(os.path.join(PROJECT_DIR, "data", "processed",
                                    dataset, "test.jsonl"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(model_name, ckpt)
    model.to(device)
    tokenizer = None
    if model_name == "bert":
        from models.bert_sentiment import get_bert_tokenizer
        tokenizer = get_bert_tokenizer(ckpt["pretrained"])

    scores = positive_scores(model, items, model_name, ckpt, tokenizer, device)
    y_true = [it["label_id"] for it in items]
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = float(average_precision_score(y_true, scores))

    out = os.path.join(FIG_DIR, f"pr_{model_name}_{dataset}.png")
    plot_pr(precision, recall, ap, f"{model_name} / {dataset}", out)
    return {
        "model": model_name, "dataset": dataset, "device": str(device),
        "average_precision": round(ap, 4),
        "n_test": len(items), "positive_rate": round(sum(y_true) / len(y_true), 4),
        "figure": os.path.relpath(out, PROJECT_DIR),
    }


def main():
    parser = argparse.ArgumentParser(description="绘制 PR 曲线")
    parser.add_argument("--dataset", default="all",
                        help="all / chnsenticorp / weibo")
    parser.add_argument("--model", default="all",
                        help="all / textcnn / bilstm / bert")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    models = MODELS if args.model == "all" else [args.model]

    rows = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            rows = json.load(f)

    for ds in datasets:
        for m in models:
            print(f"绘制 {m} / {ds} PR 曲线 ...")
            r = run_one(m, ds, device)
            if r:
                rows = [x for x in rows
                        if not (x["model"] == m and x["dataset"] == ds)]
                rows.append(r)
                print(f"  AP {r['average_precision']:.4f} "
                      f"（正类占比 {r['positive_rate']:.4f}）")

    rows.sort(key=lambda r: (r["dataset"], r["model"]))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n结果: {os.path.relpath(OUT_JSON, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
