# -*- coding: utf-8 -*-
"""把 ABSA-QUAD（Rest15+Rest16，即 SemEval-2015/2016 Task 5 餐厅域）转成
与 semeval2014_full 同格式的 JSONL，用于跨年份评测。

来源：hf-mirror datasets/NEUDM/absa-quad（Generation/{train,dev,test}.jsonl）。
原始标注为 (aspect_term, category, polarity, opinion) 四元组；本脚本只取
term + polarity，用大小写不敏感匹配在句中定位 start/end。

输出：data/processed/semeval2016/{train,test}.jsonl
字段：{"id": ..., "text": ..., "aspects": [{term, start, end, polarity}, ...]}

用法：.venv\\Scripts\\python.exe scripts/prepare_semeval2016.py
"""

import ast
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

RAW = os.path.join(PROJECT_DIR, "data", "raw", "semeval2016")
OUT = os.path.join(PROJECT_DIR, "data", "processed", "semeval2016")


def convert(in_file, prefix):
    rows = [json.loads(l) for l in open(in_file, encoding="utf-8") if l.strip()]
    out, no_aspect, missed = [], 0, 0
    for i, r in enumerate(rows):
        text = ast.literal_eval(r["input"])[0]
        quads = ast.literal_eval(r["output"])
        aspects = []
        for term, category, polarity, opinion in quads:
            if term in ("NULL", "null", ""):
                continue
            idx = text.lower().find(term.lower())
            if idx < 0:
                missed += 1
                continue
            aspects.append({"term": term, "start": idx,
                            "end": idx + len(term), "polarity": polarity})
        if not aspects:
            no_aspect += 1
        out.append({"id": f"{prefix}_{i}", "text": text, "aspects": aspects})
    return out, no_aspect, missed


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = {}
    for split in ("train", "test"):
        src = os.path.join(RAW, f"absa_quad_{split}.jsonl")
        rows, no_aspect, missed = convert(src, split)
        dst = os.path.join(OUT, f"{split}.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_terms = sum(len(r["aspects"]) for r in rows)
        manifest[split] = {"sentences": len(rows), "aspect_terms": n_terms,
                           "sentences_without_aspect": no_aspect,
                           "unmatched_terms": missed}
        print(f"{split}: {len(rows)} 句 / {n_terms} 方面词 / {no_aspect} 句无方面 / {missed} 未定位")

    with open(os.path.join(PROJECT_DIR, "results", "absa", "semeval2016_manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump({"source": "hf-mirror datasets/NEUDM/absa-quad (Rest15+Rest16)",
                   "splits": manifest}, f, ensure_ascii=False, indent=2)
    print("manifest 已写入 results/absa/semeval2016_manifest.json")


if __name__ == "__main__":
    main()
