# -*- coding: utf-8 -*-
"""数据一致性校验：确认本地数据齐备、格式合法、标签分布可解释。

数据目录不入库（体积大），团队成员各自下载后容易缺文件或用错版本。
本脚本给出统一的体检报告，便于提交前自查、也便于复现时定位问题。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/check_data.py
    .venv\\Scripts\\python.exe scripts/check_data.py --strict   # 缺失即非零退出
"""

import argparse
import json
import os
import sys
from collections import Counter

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from data.dataset import LABEL_ID_TO_NAME, read_jsonl  # noqa: E402

PROCESSED = os.path.join(PROJECT_DIR, "data", "processed")

# (相对路径, 说明, 是否必需)
EXPECTED = [
    ("chnsenticorp/train.jsonl", "酒店评论 训练", True),
    ("chnsenticorp/val.jsonl", "酒店评论 验证", True),
    ("chnsenticorp/test.jsonl", "酒店评论 测试", True),
    ("weibo/train.jsonl", "微博情感 训练", True),
    ("weibo/val.jsonl", "微博情感 验证", False),
    ("weibo/test.jsonl", "微博情感 测试", True),
    ("semeval2014/semeval2014_rest_train.jsonl", "SemEval 餐厅 训练", True),
    ("semeval2014/semeval2014_rest_test.jsonl", "SemEval 餐厅 测试", False),
    ("semeval2014/semeval2014_laptop_train.jsonl", "SemEval 笔记本 训练", True),
    ("semeval2014/semeval2014_laptop_test.jsonl", "SemEval 笔记本 测试", False),
    ("douban/douban.jsonl", "豆瓣短评（弱标签）", False),
]


def check_classification(items):
    """分类样本：text 非空、label_id 合法、无重复。"""
    problems = []
    texts = Counter()
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            problems.append(f"第 {i} 条不是对象")
            continue
        if not it.get("text") or not str(it["text"]).strip():
            problems.append(f"第 {i} 条 text 为空")
        lid = it.get("label_id")
        if lid is not None and lid not in LABEL_ID_TO_NAME:
            problems.append(f"第 {i} 条 label_id={lid} 超出 0/1/2")
        texts[it.get("text")] += 1
    dup = sum(1 for v in texts.values() if v > 1)
    if dup:
        problems.append(f"存在 {dup} 条重复文本")
    return problems


def check_aspect(items):
    """方面级样本：aspects 为列表，元素含 term 与 polarity。"""
    problems = []
    for i, it in enumerate(items[:2000]):
        if "aspects" not in it:
            problems.append(f"第 {i} 条缺少 aspects 字段")
            break
        for a in it["aspects"]:
            if not a.get("term"):
                problems.append(f"第 {i} 条存在空 term")
                break
    return problems


def summarize(items, is_aspect=False):
    labels = Counter(it.get("label_id") for it in items if "label_id" in it)
    lens = [len(it.get("text", "")) for it in items]
    info = {
        "count": len(items),
        "label_distribution": {LABEL_ID_TO_NAME.get(k, str(k)): v
                               for k, v in sorted(labels.items(), key=lambda x: str(x[0]))},
        "avg_len": round(sum(lens) / len(lens), 1) if lens else 0,
        "max_len": max(lens) if lens else 0,
    }
    if is_aspect:
        info["aspects_total"] = sum(len(it.get("aspects") or []) for it in items)
    return info


def check_leakage(splits):
    """检查同一文本是否跨划分出现。

    文本级重复会直接抬高测试指标，而且从结果上看不出来，必须显式检查。
    splits: [(名称, train路径, val路径, test路径)]
    """
    results = []
    for name, tr, va, te in splits:
        paths = [tr, va, te]
        if not all(os.path.exists(p) for p in paths):
            continue
        sets = [{r["text"].strip() for r in read_jsonl(p)} for p in paths]
        results.append({
            "dataset": name,
            "train_size": len(sets[0]),
            "test_size": len(sets[2]),
            "train_test": len(sets[0] & sets[2]),
            "train_val": len(sets[0] & sets[1]),
            "val_test": len(sets[1] & sets[2]),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="数据一致性校验")
    parser.add_argument("--strict", action="store_true", help="缺失必需文件时非零退出")
    args = parser.parse_args()

    if not os.path.isdir(PROCESSED):
        print(f"未找到数据目录: {PROCESSED}")
        print("请先运行 scripts/prepare_data.py 下载并整理数据")
        return 1

    missing, bad, rows = [], [], []
    for rel, desc, required in EXPECTED:
        path = os.path.join(PROCESSED, rel)
        if not os.path.exists(path):
            rows.append((rel, desc, "缺失", "-", "-"))
            if required:
                missing.append(rel)
            continue
        try:
            items = read_jsonl(path)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            bad.append(f"{rel}: 解析失败 {e}")
            rows.append((rel, desc, "损坏", "-", "-"))
            continue

        is_aspect = "semeval" in rel
        problems = check_aspect(items) if is_aspect else check_classification(items)
        if problems:
            bad.extend(f"{rel}: {p}" for p in problems[:3])
        info = summarize(items, is_aspect)
        dist = "/".join(f"{k}{v}" for k, v in info["label_distribution"].items())
        rows.append((rel, desc, f"{info['count']}", dist or "-",
                     f"{info['avg_len']}"))

    print(f"{'文件':<44}{'说明':<16}{'条数':>8}{'标签分布':>22}{'均长':>7}")
    print("-" * 97)
    for rel, desc, cnt, dist, ln in rows:
        print(f"{rel:<44}{desc:<16}{cnt:>8}{dist:>22}{ln:>7}")

    print()
    leaks = check_leakage([
        ("chnsenticorp",
         os.path.join(PROCESSED, "chnsenticorp/train.jsonl"),
         os.path.join(PROCESSED, "chnsenticorp/val.jsonl"),
         os.path.join(PROCESSED, "chnsenticorp/test.jsonl")),
        ("weibo",
         os.path.join(PROCESSED, "weibo/train.jsonl"),
         os.path.join(PROCESSED, "weibo/val.jsonl"),
         os.path.join(PROCESSED, "weibo/test.jsonl")),
    ])
    if leaks:
        print("跨划分泄漏检查（同一文本是否出现在多个划分）")
        print(f"{'数据集':<14}{'去重train':>10}{'去重test':>10}"
              f"{'train∩test':>12}{'train∩val':>11}{'val∩test':>10}")
        for r in leaks:
            print(f"{r['dataset']:<14}{r['train_size']:>10}{r['test_size']:>10}"
                  f"{r['train_test']:>12}{r['train_val']:>11}{r['val_test']:>10}")
        bad_leak = [r for r in leaks if r["train_test"]]
        if bad_leak:
            print()
            for r in bad_leak:
                pct = r["train_test"] / r["test_size"] * 100
                print(f"  注意：{r['dataset']} 测试集有 {r['train_test']} 条"
                      f"（{pct:.2f}%）与训练集重复，指标可能略微偏高")
        else:
            print("  未发现 train/test 泄漏")
        print()

    if missing:
        print(f"缺少必需文件 {len(missing)} 个：{', '.join(missing)}")
    if bad:
        print(f"发现 {len(bad)} 处格式问题：")
        for b in bad[:10]:
            print(f"  - {b}")
    if not missing and not bad:
        print("校验通过：文件齐备、格式合法。")
        return 0
    return 1 if (args.strict and (missing or bad)) else 0


if __name__ == "__main__":
    sys.exit(main())
