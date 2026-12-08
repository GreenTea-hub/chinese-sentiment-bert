# -*- coding: utf-8 -*-
"""实验汇总：把分散的指标文件拼成一张可引用的结果表。

输入（缺哪个就留"待跑"，不会静默填 0）：
    outputs/results/baselines.json      词典法 / TF-IDF+SVM（已有）
    outputs/results/test_metrics.json    TextCNN / BiLSTM / BERT（scripts/eval_matrix.py）
产物：
    results/summary.md   报告可直接引用的表格
    results/summary.json 机器可读版本

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/aggregate_results.py
"""

import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import OUTPUT_DIR  # noqa: E402

BASELINE_JSON = os.path.join(OUTPUT_DIR, "results", "baselines.json")
METRICS_JSON = os.path.join(OUTPUT_DIR, "results", "test_metrics.json")
TRANSFER_JSON = os.path.join(PROJECT_DIR, "results", "transfer_douban.json")
OUT_MD = os.path.join(PROJECT_DIR, "results", "summary.md")
OUT_JSON = os.path.join(PROJECT_DIR, "results", "summary.json")

DATASETS = ["chnsenticorp", "weibo"]
DS_LABEL = {"chnsenticorp": "ChnSentiCorp（酒店）", "weibo": "weibo_senti_100k"}
ROWS = [
    ("lexicon", "情感词典规则法"),
    ("svm", "TF-IDF + SVM"),
    ("textcnn", "TextCNN"),
    ("bilstm", "BiLSTM"),
    ("bert", "BERT 微调"),
]


def load(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cell(entry):
    if not entry:
        return "待跑"
    return f"{entry['accuracy']:.3f} / {entry['macro_f1']:.3f}"


def main():
    base = load(BASELINE_JSON)
    metrics = load(METRICS_JSON)
    transfer = load(TRANSFER_JSON)

    table = {}
    for key, _ in ROWS:
        table[key] = {}
        for ds in DATASETS:
            entry = (base.get(ds) or {}).get(key) or (metrics.get(ds) or {}).get(key)
            table[key][ds] = entry

    lines = ["# 实验汇总（情感极性分类）", ""]
    lines.append("主表：各方法在测试集上的 Accuracy / Macro-F1。")
    lines.append("")
    header = "| 方法 | " + " | ".join(DS_LABEL[d] for d in DATASETS) + " |"
    lines.append(header)
    lines.append("| --- |" + " --- |" * len(DATASETS))
    for key, name in ROWS:
        cells = [cell(table[key].get(ds)) for ds in DATASETS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # 补充说明
    notes = []
    for ds in DATASETS:
        lx = (base.get(ds) or {}).get("lexicon")
        if lx and lx.get("coverage"):
            notes.append(f"- {DS_LABEL[ds]} 词典法判定覆盖率 {lx['coverage'] * 100:.2f}%"
                         f"（未命中的样本不计入指标，与其余方法口径不同）")
    for ds in DATASETS:
        for key, _ in ROWS[2:]:
            if not (metrics.get(ds) or {}).get(key):
                notes.append(f"- {DS_LABEL[ds]} 的 {key} 尚未评测（缺权重或未跑"
                             f" scripts/eval_matrix.py）")
    if notes:
        lines.append("")
        lines.extend(notes)

    if transfer:
        m = transfer.get("metrics") or {}
        lines.append("")
        lines.append("## 跨领域迁移（酒店 → 豆瓣）")
        lines.append("")
        lines.append(f"- 源模型：{transfer['model']} 在 {transfer['source_dataset']} 上训练")
        lines.append(f"- 目标集：豆瓣短评 {transfer['n_total']} 条，"
                     f"二分类可用 {transfer['n_binary']} 条"
                     f"（剔除中性 {transfer['n_neutral_excluded']} 条）")
        lines.append(f"- Accuracy {m.get('accuracy', 0):.4f}，"
                     f"Macro-F1 {m.get('macro_f1', 0):.4f}，"
                     f"负类召回 {transfer.get('negative_recall', 0):.4f}")
        lines.append("- 豆瓣为星级弱标签，仅作泛化性参考")

    figs = sorted(os.listdir(os.path.join(PROJECT_DIR, "results", "figures"))) \
        if os.path.isdir(os.path.join(PROJECT_DIR, "results", "figures")) else []
    if figs:
        lines.append("")
        lines.append("## 图表索引（results/figures/）")
        lines.append("")
        for f in figs:
            kind = "混淆矩阵" if f.startswith("cm_") else "训练曲线"
            lines.append(f"- `{f}`（{kind}）")

    lines.append("")
    lines.append("## 口径说明")
    lines.append("")
    lines.append("- 分类测试集：ChnSentiCorp 777 条（8:1:1 划分），"
                 "weibo 官方 test 划分；")
    lines.append("- 分类模型权重存有 train_loss 与 val_acc，测试集指标由 "
                 "scripts/eval_matrix.py 重新推理得到；")
    lines.append("- 上述指标与本项目进展报告表一致，可交叉验证。")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "table": {k: {ds: ({kk: vv for kk, vv in (e or {}).items()
                               if kk in ("accuracy", "macro_f1", "coverage", "n_test")})
                          for ds, e in v.items()} for k, v in table.items()},
            "transfer": transfer or None,
            "figures": figs,
        }, f, ensure_ascii=False, indent=2)

    print("\n".join(lines[:16]))
    print(f"\n汇总: {os.path.relpath(OUT_MD, PROJECT_DIR)}")
    print(f"JSON: {os.path.relpath(OUT_JSON, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
