# -*- coding: utf-8 -*-
"""ABSA 错误归因：把联合模型的错误按类型拆开，供报告做误差分析。

四类归因（方面抽取与极性判断分别定位）：
    miss      完全漏检：gold 有该方面，预测没有任何 span 与之重叠
    boundary  边界偏移：有重叠但不完全相等（多字/少字/切分错位）
    spurious  过检：预测出的 span 找不到对应 gold
    polarity  极性判反：span 完全命中，但极性标签不同

另一类 polarity_unknown 表示金标注缺极性（官方测试集），不计入极性统计。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/absa_error_analysis.py \\
        --domain restaurant --ckpt outputs/absa_joint_restaurant.pt \\
        --test-file data/processed/semeval2014/semeval2014_rest_test.jsonl
"""

import argparse
import json
import os
import sys
from collections import Counter

import torch
from torch.utils.data import DataLoader

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import DATA_DIR, MAX_SEQ_LEN  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from models.absa_joint import BertAbsaJoint  # noqa: E402
from train_absa import (  # noqa: E402
    EN_BERT,
    ID_TO_POLARITY,
    AbsaDataset,
    prepare_absa_dataset,
)

RESULT_DIR = os.path.join(PROJECT_DIR, "results", "absa")


def overlap(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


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
def analyze(model, dataset, items, device, tokenizer, limit=None):
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    counts = Counter()
    examples = []
    n = 0

    for idx, batch in enumerate(loader):
        if limit and idx >= limit:
            break
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        ex_logits, pol_logits = model(ids, mask, return_spans=True)
        length = int(mask[0].sum().item())
        pred_spans = decode_spans(ex_logits.argmax(dim=-1).cpu()[0].tolist(), length)
        pred_pols = (pol_logits.argmax(dim=-1).cpu().tolist()[:len(pred_spans)]
                     if pol_logits is not None else [None] * len(pred_spans))

        gold_spans = list(dataset.samples[idx].aspect_spans)
        gold_pols = list(dataset.samples[idx].aspect_polarities)

        matched_pred = set()
        for gs, gp in zip(gold_spans, gold_pols):
            exact = [j for j, ps in enumerate(pred_spans) if ps == gs]
            if exact:
                j = exact[0]
                matched_pred.add(j)
                counts["span_exact"] += 1
                if gp < 0:
                    counts["polarity_unknown"] += 1
                elif pred_pols[j] == gp:
                    counts["polarity_correct"] += 1
                else:
                    counts["polarity"] += 1
                    if len(examples) < 40:
                        examples.append({
                            "type": "polarity", "text": items[idx]["text"],
                            "gold": ID_TO_POLARITY.get(gp, gp),
                            "pred": ID_TO_POLARITY.get(pred_pols[j], pred_pols[j]),
                        })
                continue
            near = [j for j, ps in enumerate(pred_spans) if overlap(ps, gs)]
            matched_pred.update(near)
            if near:
                counts["boundary"] += 1
                if len(examples) < 40:
                    examples.append({
                        "type": "boundary", "text": items[idx]["text"],
                        "gold_span": list(gs), "pred_span": list(pred_spans[near[0]]),
                    })
            else:
                counts["miss"] += 1
                if len(examples) < 40:
                    examples.append({
                        "type": "miss", "text": items[idx]["text"],
                        "gold_span": list(gs),
                        "gold": ID_TO_POLARITY.get(gp, gp) if gp >= 0 else None,
                    })
        for j, ps in enumerate(pred_spans):
            if j not in matched_pred:
                counts["spurious"] += 1
                if len(examples) < 40:
                    examples.append({
                        "type": "spurious", "text": items[idx]["text"],
                        "pred_span": list(ps),
                        "pred": ID_TO_POLARITY.get(pred_pols[j], pred_pols[j]) if j < len(pred_pols) else None,
                    })
        n += 1

    total_gold = counts["span_exact"] + counts["boundary"] + counts["miss"]
    total_pred = counts["span_exact"] + counts["boundary"] + counts["spurious"]
    judged = counts["polarity_correct"] + counts["polarity"]
    summary = {
        "sentences": n,
        "gold_aspects": total_gold,
        "pred_aspects": total_pred,
        "span_exact": counts["span_exact"],
        "miss": counts["miss"],
        "boundary": counts["boundary"],
        "spurious": counts["spurious"],
        "polarity_correct": counts["polarity_correct"],
        "polarity_error": counts["polarity"],
        "polarity_unknown": counts["polarity_unknown"],
        "span_exact_rate": round(counts["span_exact"] / total_gold, 4) if total_gold else None,
        "miss_rate": round(counts["miss"] / total_gold, 4) if total_gold else None,
        "boundary_rate": round(counts["boundary"] / total_gold, 4) if total_gold else None,
        "polarity_acc": round(counts["polarity_correct"] / judged, 4) if judged else None,
    }
    return summary, examples


def write_report(domain, summary, examples, out_tag):
    os.makedirs(RESULT_DIR, exist_ok=True)
    jp = os.path.join(RESULT_DIR, f"error_analysis_{domain}{out_tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "examples": examples}, f,
                  ensure_ascii=False, indent=2)

    mp = os.path.join(RESULT_DIR, f"error_analysis_{domain}{out_tag}.md")
    lines = [f"# ABSA 错误归因：{domain}", ""]
    lines.append(f"- 评测句数 {summary['sentences']}，gold 方面 {summary['gold_aspects']}，"
                 f"预测方面 {summary['pred_aspects']}")
    lines.append("")
    lines.append("| 类型 | 数量 | 占 gold 方面 | 说明 |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(f"| 完全命中 | {summary['span_exact']} | {summary['span_exact_rate']} | span 与极性均需正确才计入极性 |")
    lines.append(f"| 漏检 | {summary['miss']} | {summary['miss_rate']} | 有 gold，预测无重叠 |")
    lines.append(f"| 边界偏移 | {summary['boundary']} | {summary['boundary_rate']} | 有重叠但不完全相等 |")
    lines.append(f"| 过检 | {summary['spurious']} | — | 预测方面无对应 gold |")
    lines.append("")
    lines.append(f"- 极性判反 {summary['polarity_error']}，极性准确率 "
                 f"{summary['polarity_acc']}")
    if summary["polarity_unknown"]:
        lines.append(f"- 金标注缺极性 {summary['polarity_unknown']}（不计入极性统计）")
    lines.append("")
    lines.append("## 样例")
    lines.append("")
    for ex in examples[:15]:
        lines.append(f"- **{ex['type']}**：{ex['text'][:90]}")
        lines.append(f"  `{json.dumps(ex, ensure_ascii=False)}`")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return jp, mp


def main():
    parser = argparse.ArgumentParser(description="ABSA 错误归因")
    parser.add_argument("--domain", choices=["restaurant", "laptop"], default="restaurant")
    parser.add_argument("--ckpt", required=True, help="权重路径")
    parser.add_argument("--test-file", required=True, help="带极性标注的 JSONL")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="只分析前 N 句（0=全部）")
    parser.add_argument("--tag", default="", help="结果文件名后缀")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    items = read_jsonl(args.test_file)
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)
    dataset = AbsaDataset(prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BertAbsaJoint(pretrained_name=ckpt.get("pretrained", EN_BERT),
                          num_polarities=4)
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device)

    summary, examples = analyze(model, dataset, items, args.device, tokenizer,
                                limit=args.limit or None)
    jp, mp = write_report(args.domain, summary, examples, args.tag)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n结果: {jp}\n报告: {mp}")


if __name__ == "__main__":
    main()
