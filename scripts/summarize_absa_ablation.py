# -*- coding: utf-8 -*-
"""汇总 ABSA 消融：把散在各 run 目录的 history 聚成对比表。

口径与主矩阵一致：取每个 run 的**最后一轮**指标（不是最优轮），避免在同一
验证集上挑轮次的乐观偏差。产出 results/absa/ablation.md 与 ablation.json。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/summarize_absa_ablation.py
"""

import glob
import json
import os
import statistics
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import OUTPUT_DIR  # noqa: E402

RUN_ROOT = os.path.join(OUTPUT_DIR, "absa")
OUT_MD = os.path.join(PROJECT_DIR, "results", "absa", "ablation.md")
OUT_JSON = os.path.join(PROJECT_DIR, "results", "absa", "ablation.json")

# run_id 分组；no_pol 最初的 fold1 用了不带序号的名字，一并纳入
GROUPS = [
    ("restaurant 基线（5 折）", [f"rest__fold{i}" for i in range(1, 6)]),
    ("restaurant 无极性监督（5 折）",
     ["rest__no_pol"] + [f"rest__no_pol_fold{i}" for i in range(2, 6)]),
    ("restaurant 冻结前 6 层", ["rest__freeze6"]),
    ("restaurant lr=1e-5", ["rest__lr1e-5"]),
    ("laptop 基线（5 折）", [f"laptop__fold{i}" for i in range(1, 6)]),
    ("laptop 无极性监督（5 折）",
     ["laptop__no_pol"] + [f"laptop__no_pol_fold{i}" for i in range(2, 6)]),
]


def load_last_epoch(run_id):
    path = os.path.join(RUN_ROOT, run_id, "history.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        hist = json.load(f)["history"]
    return hist[-1] if hist else None


def agg(values):
    if not values:
        return None
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(sd, 4), "n": len(values)}


def main():
    rows = []
    for label, ids in GROUPS:
        found = [(rid, load_last_epoch(rid)) for rid in ids]
        found = [(rid, h) for rid, h in found if h]
        if not found:
            print(f"跳过（无产物）: {label}")
            continue
        rows.append({
            "group": label,
            "runs": [rid for rid, _ in found],
            "ate_f1": agg([h["ate_f1"] for _, h in found]),
            "aspect_f1": agg([h["aspect_f1"] for _, h in found]),
            "epochs": sorted({h["epoch"] for _, h in found}),
        })

    def f(a):
        if not a:
            return "—"
        return f"{a['mean']:.4f} ± {a['std']:.4f}" if a["n"] > 1 else f"{a['mean']:.4f}"

    lines = ["# ABSA 消融汇总", "",
             "口径：每个 run 取最后一轮指标，与主矩阵一致。", "",
             "| 配置 | 折数 | ATE-F1 | Aspect-F1 |", "| --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['ate_f1']['n']} | {f(r['ate_f1'])} | "
                     f"{f(r['aspect_f1'])} |")

    lines += ["", "## 分组明细", ""]
    for r in rows:
        lines.append(f"- **{r['group']}**：`{'`、`'.join(r['runs'])}`")

    with open(OUT_JSON, "w", encoding="utf-8") as fo:
        json.dump(rows, fo, ensure_ascii=False, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")

    print("\n".join(lines[:12]))
    print(f"\n结果: {os.path.relpath(OUT_MD, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
