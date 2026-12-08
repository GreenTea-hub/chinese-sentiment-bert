# -*- coding: utf-8 -*-
"""方面情感分类准确率：报告 4.3 单列的指标，此前只在误差分析里出现过。

口径：只统计 span 完全命中的方面词，在其上计算极性分类 Accuracy
（与 Aspect-level F1 的分母一致，便于对照）。对 2 域 x 5 折分别计算并汇总
均值 ± 标准差，产出 results/absa/polarity_accuracy.{json,md}。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/absa_polarity_accuracy.py --device cuda
"""

import argparse
import json
import os
import statistics
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import MAX_SEQ_LEN  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from models.absa_joint import BertAbsaJoint  # noqa: E402
from train_absa import EN_BERT, AbsaDataset, prepare_absa_dataset  # noqa: E402

OUT_DIR = os.path.join(PROJECT_DIR, "data", "processed", "semeval2014_full")
CKPT_DIR = os.path.join(PROJECT_DIR, "outputs", "absa")
RESULT_JSON = os.path.join(PROJECT_DIR, "results", "absa", "polarity_accuracy.json")
RESULT_MD = os.path.join(PROJECT_DIR, "results", "absa", "polarity_accuracy.md")
DOMAIN_TAG = {"restaurant": "rest", "laptop": "laptop"}


def decode_spans(tags, length):
    spans, cur = [], None
    for i, t in enumerate(tags[:length]):
        if t == 0:
            cur = i
        elif t == 2 and cur is not None:
            spans.append((cur, i))
            cur = None
    if cur is not None:
        spans.append((cur, length))
    return spans


@torch.no_grad()
def accuracy_on_fold(domain, fold, device, tokenizer):
    run_id = f"{DOMAIN_TAG[domain]}__fold{fold}"
    ckpt_path = os.path.join(CKPT_DIR, run_id, "ckpt.pt")
    if not os.path.exists(ckpt_path):
        return None

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BertAbsaJoint(pretrained_name=ckpt.get("pretrained", EN_BERT),
                          num_polarities=4)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    items = read_jsonl(os.path.join(OUT_DIR, f"{domain}_fold{fold}_test.jsonl"))
    dataset = AbsaDataset(prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN))
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    correct = total = 0
    span_hits = 0
    for idx, batch in enumerate(loader):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        ex_logits, pol_logits = model(ids, mask, return_spans=True)
        length = int(mask[0].sum().item())
        pred_spans = decode_spans(ex_logits.argmax(dim=-1)[0].cpu().tolist(), length)
        pred_pols = (pol_logits.argmax(dim=-1).cpu().tolist()[:len(pred_spans)]
                     if pol_logits is not None else [])

        gold_spans = list(dataset.samples[idx].aspect_spans)
        gold_pols = list(dataset.samples[idx].aspect_polarities)
        for gs, gp in zip(gold_spans, gold_pols):
            if gp < 0 or gs not in pred_spans:
                continue
            span_hits += 1
            j = pred_spans.index(gs)
            if j < len(pred_pols) and pred_pols[j] == gp:
                correct += 1
            total += 1

    return {
        "domain": domain, "fold": fold, "run_id": run_id,
        "span_hits": span_hits, "judged": total, "correct": correct,
        "polarity_accuracy": round(correct / total, 4) if total else None,
    }


def agg(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    if len(vals) == 1:
        return {"mean": vals[0], "std": 0.0, "n": 1}
    return {"mean": statistics.mean(vals), "std": statistics.stdev(vals),
            "n": len(vals)}


def main():
    parser = argparse.ArgumentParser(description="方面情感分类准确率")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)

    summary = {}
    for dom in DOMAIN_TAG:
        rows = []
        for k in range(1, 6):
            r = accuracy_on_fold(dom, k, device, tokenizer)
            if r:
                rows.append(r)
                print(f"{dom} fold{k}: 极性准确率 {r['polarity_accuracy']} "
                      f"（{r['correct']}/{r['judged']}）")
        summary[dom] = {
            "folds": rows,
            "polarity_accuracy": agg([r["polarity_accuracy"] for r in rows]),
            "note": "分母为 span 完全命中的方面词，与 Aspect-level F1 口径一致",
        }

    os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["# 方面情感分类准确率", "",
             "> 口径：仅统计方面词 span 完全命中的样本，在其上计算极性分类 Accuracy。", "",
             "| 领域 | 极性准确率 | 折数 |", "| --- | --- | --- |"]
    for dom, s in summary.items():
        a = s["polarity_accuracy"]
        val = "—" if not a else (
            f"{a['mean']:.4f}" if a["n"] == 1
            else f"{a['mean']:.4f} ± {a['std']:.4f}")
        lines.append(f"| {dom} | {val} | {a['n'] if a else 0} |")
    with open(RESULT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\n结果: {os.path.relpath(RESULT_MD, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
