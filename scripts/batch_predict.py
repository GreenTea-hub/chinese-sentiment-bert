# -*- coding: utf-8 -*-
"""批量预测：对文本文件逐行推理，输出 JSONL 或 CSV。

服务上线前最常用的形态——一次导入几百条评论，直接拿结构化结果。走的是
serve.SentimentService，模型只加载一次，批量前向而不是逐条重建模型。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/batch_predict.py --input reviews.txt
    .venv\\Scripts\\python.exe scripts/batch_predict.py --input reviews.txt \\
        --format csv --output outputs/batch.csv --aspects
"""

import argparse
import csv
import json
import os
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))


def read_input(path):
    if path == "-":
        return [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    parser = argparse.ArgumentParser(description="批量情感预测")
    parser.add_argument("--input", required=True, help="文本文件，每行一条；- 表示标准输入")
    parser.add_argument("--output", default="-", help="输出路径；- 表示标准输出")
    parser.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    parser.add_argument("--model", default="bert", choices=["textcnn", "bilstm", "bert"])
    parser.add_argument("--dataset", default="chnsenticorp",
                        choices=["chnsenticorp", "weibo"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--aspects", action="store_true", help="同时输出方面级结果")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    from serve import SentimentService

    texts = read_input(args.input)
    if not texts:
        print("输入为空")
        return 1

    t0 = time.perf_counter()
    svc = SentimentService(classifier=args.model, dataset=args.dataset,
                           device=args.device)
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    results = []
    for i in range(0, len(texts), args.batch_size):
        chunk = texts[i:i + args.batch_size]
        results.extend(svc.analyze_many(chunk, with_aspects=args.aspects))
    elapsed = time.perf_counter() - t1

    out = sys.stdout if args.output == "-" else open(args.output, "w",
                                                     encoding="utf-8", newline="")
    try:
        if args.format == "jsonl":
            for r in results:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            writer = csv.writer(out)
            head = ["text", "label", "confidence"]
            if args.aspects:
                head.append("aspects")
            writer.writerow(head)
            for r in results:
                row = [r["text"], r["label"], f"{r['confidence']:.4f}"]
                if args.aspects:
                    row.append("; ".join(
                        f"{a['term']}:{a['polarity']}" for a in r.get("aspects", [])))
                writer.writerow(row)
    finally:
        if out is not sys.stdout:
            out.close()

    n = len(results)
    print(f"\n共 {n} 条 | 加载 {load_sec:.1f}s | 推理 {elapsed:.1f}s "
          f"| {n / elapsed:.1f} 条/秒", file=sys.stderr)
    counts = {}
    for r in results:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print("分布: " + "，".join(f"{k} {v}" for k, v in sorted(counts.items())),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
