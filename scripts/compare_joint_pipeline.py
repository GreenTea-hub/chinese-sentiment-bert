# -*- coding: utf-8 -*-
"""联合训练 vs 流水线对比（进展报告「后续实验」明确要求）。

- 联合模型：BERT 共享编码，BIO 抽取头 + 极性头 jointly trained
- 流水线：复用联合模型的 BIO 抽取头抽方面，再用独立 TD-LSTM 逐个判极性

两者用同一批折数据、同一批 gold 标注，比较 ATE-F1 与 Aspect-level F1。
流水线额外依赖 TD-LSTM 基线权重（scripts/train_absa_baseline.py 产出）。

产物：results/absa/joint_vs_pipeline.{json,md}
"""

import argparse
import json
import os
import statistics
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import MAX_SEQ_LEN, OUTPUT_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from models.absa_joint import BertAbsaJoint  # noqa: E402
from models.td_lstm import TargetLSTM  # noqa: E402
from train_absa import (  # noqa: E402
    EN_BERT, AbsaDataset, compute_aspect_metrics, prepare_absa_dataset,
)

DATA_DIR = os.path.join(OUTPUT_DIR, "..", "data", "processed", "semeval2014_full")
CKPT_DIR = os.path.join(OUTPUT_DIR, "absa")
BASELINE_DIR = os.path.join(OUTPUT_DIR, "absa_baselines")
RESULT_JSON = os.path.join(PROJECT_DIR, "results", "absa",
                           "joint_vs_pipeline.json")
RESULT_MD = os.path.join(PROJECT_DIR, "results", "absa", "joint_vs_pipeline.md")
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
def evaluate_fold(domain, fold, device, tokenizer):
    """用流水线（联合抽取 + TD-LSTM 判极性）评测一折。"""
    joint_path = os.path.join(CKPT_DIR,
                              f"{DOMAIN_TAG[domain]}__fold{fold}", "ckpt.pt")
    baseline_path = os.path.join(BASELINE_DIR,
                                 f"td_lstm_{domain}_fold{fold}", "ckpt.pt")
    if not (os.path.exists(joint_path) and os.path.exists(baseline_path)):
        return None

    jc = torch.load(joint_path, map_location="cpu", weights_only=False)
    joint = BertAbsaJoint(pretrained_name=jc.get("pretrained", EN_BERT),
                          num_polarities=4)
    joint.load_state_dict(jc["state_dict"])
    joint.to(device)
    joint.eval()

    bc = torch.load(baseline_path, map_location="cpu", weights_only=False)
    baseline = TargetLSTM(vocab_size=bc["vocab_size"], num_labels=4)
    baseline.load_state_dict(bc["state_dict"])
    baseline.to(device)
    baseline.eval()

    items = read_jsonl(os.path.join(DATA_DIR, f"{domain}_fold{fold}_test.jsonl"))
    dataset = AbsaDataset(prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN))

    pred_spans_all, pred_pols_all = [], []
    gold_spans_all, gold_pols_all = [], []

    for i in range(len(dataset)):
        ids = torch.tensor([dataset.samples[i].input_ids], dtype=torch.long).to(device)
        mask = torch.tensor([dataset.samples[i].attention_mask], dtype=torch.long).to(device)
        ex_logits, _ = joint(ids, mask, return_spans=True)
        length = int(mask.sum().item())
        spans = decode_spans(ex_logits.argmax(dim=-1)[0].cpu().tolist(), length)

        pols = []
        for s, e in spans:
            if e <= s:
                pols.append(2)
                continue
            span_t = torch.tensor([[s, e]], dtype=torch.long).to(device)
            logits = baseline(ids, span_t, mask)
            pols.append(int(logits.argmax(dim=-1).item()))

        pred_spans_all.append(spans)
        pred_pols_all.append(pols)
        gold_spans_all.append(dataset.samples[i].aspect_spans)
        gold_pols_all.append(dataset.samples[i].aspect_polarities)

    metrics = compute_aspect_metrics(pred_spans_all, gold_spans_all,
                                     pred_pols_all, gold_pols_all)
    history = jc.get("history") or []
    joint_last = history[-1] if history else {}
    return {
        "domain": domain, "fold": fold,
        "joint_ate_f1": joint_last.get("ate_f1"),
        "joint_aspect_f1": joint_last.get("aspect_f1"),
        "pipeline_ate_f1": metrics["ate_f1"],
        "pipeline_aspect_f1": metrics["aspect_f1"],
    }


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if len(vals) == 1:
        return {"mean": vals[0], "std": 0.0, "n": 1}
    return {"mean": statistics.mean(vals), "std": statistics.stdev(vals),
            "n": len(vals)}


def main():
    parser = argparse.ArgumentParser(description="联合 vs 流水线对比")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)

    summary = {}
    for dom in DOMAIN_TAG:
        rows = []
        for k in range(1, 6):
            r = evaluate_fold(dom, k, device, tokenizer)
            if r:
                rows.append(r)
                print(f"{dom} fold{k}: 联合 {r['joint_aspect_f1']} / "
                      f"流水线 {r['pipeline_aspect_f1']}")
        summary[dom] = {
            "folds": rows,
            "joint_aspect_f1": agg([r["joint_aspect_f1"] for r in rows]),
            "pipeline_aspect_f1": agg([r["pipeline_aspect_f1"] for r in rows]),
            "pipeline_ate_f1": agg([r["pipeline_ate_f1"] for r in rows]),
        }

    os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["# 联合训练 vs 流水线", "",
             "> 流水线 = 联合模型的 BIO 抽取头 + 独立 TD-LSTM 极性分类头；",
             "> 两者在相同折、相同 gold 标注上评测。", "",
             "| 领域 | 联合 Aspect-F1 | 流水线 Aspect-F1 | 流水线 ATE-F1 |",
             "| --- | --- | --- | --- |"]

    def f(a):
        if not a:
            return "—"
        return (f"{a['mean']:.4f}" if a["n"] == 1
                else f"{a['mean']:.4f} ± {a['std']:.4f}")

    for dom, s in summary.items():
        lines.append(f"| {dom} | {f(s['joint_aspect_f1'])} | "
                     f"{f(s['pipeline_aspect_f1'])} | {f(s['pipeline_ate_f1'])} |")
    with open(RESULT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
