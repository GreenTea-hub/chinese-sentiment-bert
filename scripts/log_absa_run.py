# -*- coding: utf-8 -*-
"""ABSA 实验台账：把一次训练的 history.json 汇总成一行写入 results/absa/runs.jsonl。

ABSA 训练按 run 分批执行（R1～R6 分散在多个时段），每批结束后把结果登记到台账，
后续写报告、做对比时统一从台账取数，避免在多份历史里手工翻找。
同一 run_id 重复登记时以最新一次为准，便于重跑后更正。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/log_absa_run.py --run-id rest__base
    .venv\\Scripts\\python.exe scripts/log_absa_run.py --all
    .venv\\Scripts\\python.exe scripts/log_absa_run.py --list
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from config import OUTPUT_DIR  # noqa: E402

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(PROJECT_DIR, "results", "absa", "runs.jsonl")
RUN_ROOT = os.path.join(OUTPUT_DIR, "absa")


def load_history(run_id):
    path = os.path.join(RUN_ROOT, run_id, "history.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到 {path}\n请先运行：src/train_absa.py --tag <tag> --domain <domain>")
    with open(path, encoding="utf-8") as f:
        return json.load(f), path


def build_record(run_id):
    """把单次 run 的 history 压缩成台账的一行。"""
    data, path = load_history(run_id)
    history = data.get("history") or []
    if not history:
        raise ValueError(f"{run_id} 的 history 为空，训练可能未完成")

    best = max(history, key=lambda h: (h.get("ate_f1", 0), h.get("aspect_f1", 0)))
    total_sec = round(sum(h.get("epoch_sec", 0) for h in history), 1)
    cfg = data.get("config") or {}

    return {
        "run_id": run_id,
        "domain": data.get("domain"),
        "tag": data.get("tag"),
        "epochs": cfg.get("epochs"),
        "lr": cfg.get("lr"),
        "batch_size": cfg.get("batch_size"),
        "train_size": cfg.get("train_size"),
        "test_size": cfg.get("test_size"),
        "best_epoch": best.get("epoch"),
        "ate_f1": best.get("ate_f1"),
        "aspect_f1": best.get("aspect_f1"),
        "total_sec": total_sec,
        "sec_per_epoch": round(total_sec / len(history), 1),
        "ckpt": f"outputs/absa/{run_id}/ckpt.pt",
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def read_ledger():
    if not os.path.exists(LEDGER):
        return []
    rows = []
    with open(LEDGER, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_ledger(rows):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def upsert(record):
    rows = [r for r in read_ledger() if r.get("run_id") != record["run_id"]]
    rows.append(record)
    rows.sort(key=lambda r: r["run_id"])
    write_ledger(rows)


def all_run_ids():
    if not os.path.isdir(RUN_ROOT):
        return []
    return sorted(d for d in os.listdir(RUN_ROOT)
                  if os.path.exists(os.path.join(RUN_ROOT, d, "history.json")))


def print_table(rows):
    if not rows:
        print("台账为空")
        return
    head = (f"{'run_id':<20}{'ATE-F1':>8}{'Aspect-F1':>11}"
            f"{'best_ep':>9}{'sec/ep':>9}{'total':>9}")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['run_id']:<20}{r.get('ate_f1', 0):>8.4f}"
              f"{r.get('aspect_f1', 0):>11.4f}{str(r.get('best_epoch', '-')):>9}"
              f"{r.get('sec_per_epoch', 0):>9.1f}{r.get('total_sec', 0):>9.1f}")


def main():
    parser = argparse.ArgumentParser(description="ABSA 实验台账登记")
    parser.add_argument("--run-id", default=None, help="如 rest__base")
    parser.add_argument("--all", action="store_true", help="登记 RUN_ROOT 下全部已完成 run")
    parser.add_argument("--list", action="store_true", help="只打印台账，不写")
    args = parser.parse_args()

    if args.list:
        print_table(read_ledger())
        return

    if args.all:
        ids = all_run_ids()
        if not ids:
            print(f"{RUN_ROOT} 下没有可登记的 run")
            return
        for rid in ids:
            upsert(build_record(rid))
            print(f"已登记: {rid}")
        print()
        print_table(read_ledger())
        return

    if not args.run_id:
        parser.error("需要 --run-id 或 --all")
    upsert(build_record(args.run_id))
    print(f"已登记: {args.run_id}")
    print_table(read_ledger())


if __name__ == "__main__":
    main()
