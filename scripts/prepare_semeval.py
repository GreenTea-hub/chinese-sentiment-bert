# -*- coding: utf-8 -*-
"""生成 SemEval-2014 的官方划分数据与交叉验证折。

按官方口径拆两种评测：
- 官方测试集（PhaseB）：只评方面抽取 ATE-F1 —— 官方未发布测试集极性标注；
- 训练集 k 折交叉验证：评方面极性 / Aspect-level F1，均值±标准差比单次 8:2
  划分更稳。

产物（data/processed/semeval2014_full/，不入库）：
    {dom}_train.jsonl             完整训练集，带 polarity 与 start/end
    {dom}_officialtest.jsonl      官方测试集，带 start/end，polarity 为 null
    {dom}_fold{k}_train.jsonl     k 折训练
    {dom}_fold{k}_test.jsonl      k 折验证

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/prepare_semeval.py --stats
    .venv\\Scripts\\python.exe scripts/prepare_semeval.py --folds 5
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from config import DATA_DIR, SEED  # noqa: E402
from data.semeval import (  # noqa: E402
    DOMAINS,
    check_offsets,
    load_official_test,
    load_train,
    stats,
    to_jsonl_records,
)

OUT_DIR = os.path.join(DATA_DIR, "processed", "semeval2014_full")


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def build_folds(records, k, seed):
    """把句子切成 k 折，返回 [(train, test), ...]。"""
    items = list(records)
    random.Random(seed).shuffle(items)
    size = len(items)
    bounds = [round(i * size / k) for i in range(k + 1)]
    folds = []
    for i in range(k):
        test = items[bounds[i]:bounds[i + 1]]
        train = items[:bounds[i]] + items[bounds[i + 1]:]
        folds.append((train, test))
    return folds


def print_stats():
    rows = [stats(d) for d in DOMAINS]
    head = (f"{'domain':<12}{'train句':>8}{'train方面':>10}{'带极性':>8}"
            f"{'test句':>8}{'test方面':>10}{'test极性':>9}")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['domain']:<12}{r['train_sentences']:>8}{r['train_terms']:>10}"
              f"{r['train_with_polarity']:>8}{r['test_sentences']:>8}"
              f"{r['test_terms']:>10}{r['test_with_polarity']:>9}")


def main():
    parser = argparse.ArgumentParser(description="SemEval-2014 官方划分与交叉验证折")
    parser.add_argument("--folds", type=int, default=0, help="生成 k 折（0 表示不生成）")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--stats", action="store_true", help="只打印规模统计")
    args = parser.parse_args()

    print_stats()
    if args.stats:
        return

    for dom in DOMAINS:
        train = to_jsonl_records(load_train(dom), keep_polarity=True)
        test = to_jsonl_records(load_official_test(dom), keep_polarity=False)

        n1 = write_jsonl(os.path.join(OUT_DIR, f"{dom}_train.jsonl"), train)
        n2 = write_jsonl(os.path.join(OUT_DIR, f"{dom}_officialtest.jsonl"), test)
        print(f"\n{dom}: train {n1} 句 -> {dom}_train.jsonl")
        print(f"{dom}: test  {n2} 句 -> {dom}_officialtest.jsonl")

        # 偏移自检：解析端的字符索引必须与标注端一致
        total = n_bad = 0
        for recs in (load_train(dom), load_official_test(dom)):
            t, b, _ = check_offsets(recs)
            total += t
            n_bad += b
        flag = "OK" if n_bad == 0 else f"异常 {n_bad}"
        print(f"{dom}: 偏移校验 {total} 个方面 -> {flag}")

        if args.folds:
            folds = build_folds(train, args.folds, args.seed)
            for i, (tr, te) in enumerate(folds, 1):
                write_jsonl(os.path.join(OUT_DIR, f"{dom}_fold{i}_train.jsonl"), tr)
                write_jsonl(os.path.join(OUT_DIR, f"{dom}_fold{i}_test.jsonl"), te)
            print(f"{dom}: {args.folds} 折已生成（seed={args.seed}）")

    print(f"\n输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
