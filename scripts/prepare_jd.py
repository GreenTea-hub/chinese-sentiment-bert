# -*- coding: utf-8 -*-
"""整理京东商品评论数据集（DAMO_NLP/jd，Apache-2.0）为统一 JSONL。

来源：https://modelscope.cn/datasets/DAMO_NLP/jd
原始 CSV 字段：sentence, label, dataset；label 0=负面 / 1=正面。
原始文件中有 354 行格式损坏（label 为空），直接丢弃。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/prepare_jd.py
"""

import csv
import hashlib
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from data.preprocess import clean_text, is_valid_text, normalize_label  # noqa: E402
from data.dataset import dataset_stats, write_jsonl  # noqa: E402

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw", "jd")
OUT_DIR = os.path.join(PROJECT_DIR, "data", "processed", "jd")
MANIFEST = os.path.join(PROJECT_DIR, "results", "jd_manifest.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(fname):
    path = os.path.join(RAW_DIR, fname)
    if not os.path.exists(path):
        print(f"缺少 {path}")
        return []
    items, bad = [], 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("label") or not row.get("sentence"):
                bad += 1
                continue
            text = clean_text(row["sentence"])
            if not is_valid_text(text):
                bad += 1
                continue
            _, label_id = normalize_label(row["label"])
            items.append({"text": text, "label": "positive" if label_id else "negative",
                          "label_id": label_id})
    print(f"{fname}: 有效 {len(items)} 条，丢弃 {bad} 条")
    return items


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {"source": "https://modelscope.cn/datasets/DAMO_NLP/jd",
                "license": "Apache-2.0", "files": {}}

    for src, dst in (("train.csv", "train.jsonl"), ("dev.csv", "test.jsonl")):
        items = convert(src)
        if not items:
            continue
        out = os.path.join(OUT_DIR, dst)
        write_jsonl(items, out)
        manifest["files"][src] = {
            "sha256": sha256(os.path.join(RAW_DIR, src)),
            "n_output": len(items),
            "output": f"data/processed/jd/{dst}",
            "stats": dataset_stats(items, name=f"jd_{dst}"),
        }

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"清单: {os.path.relpath(MANIFEST, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
