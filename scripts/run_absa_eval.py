# -*- coding: utf-8 -*-
"""ABSA 双口径评测驱动：官方测试集（ATE）+ 训练集交叉验证（极性）。

口径设计依据：
- 官方测试集只到 PhaseB，带方面词与字符偏移、**不含极性**金标注
  （带极性的 Gold 标注受 META-SHARE 学术非商业许可限制，未随公开包发布）；
- 因此在官方测试集上只报方面抽取 ATE-F1，方面极性改用训练集 k 折交叉验证。

执行方式（同一批权重服务两个口径，不额外训练）：
    每个折训练一次 -> 在该折验证集上评极性指标；
                   -> 再用该权重在官方测试集上评 ATE-F1。
官方测试集不参与训练、也不用于选轮次，故无泄漏。

聚合时取**最后一轮**指标而非最优轮：最优轮是在验证集上挑的，再拿该轮报同一
验证集会有乐观偏差；固定 3 epoch 取末轮更保守。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/run_absa_eval.py --dry-run
    .venv\\Scripts\\python.exe scripts/run_absa_eval.py --folds 5 --device cuda
    .venv\\Scripts\\python.exe scripts/run_absa_eval.py --domain restaurant --folds 5
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "processed", "semeval2014_full")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs", "absa")
RESULT_DIR = os.path.join(PROJECT_DIR, "results", "absa")
PY = sys.executable

DOMAIN_TAG = {"restaurant": "rest", "laptop": "laptop"}
FOLD_KEYS = ("ate_f1", "aspect_f1", "has_polarity_gold")


def run_env():
    """子进程固定用项目内 HF 缓存离线加载，避免联网取模型。"""
    env = os.environ.copy()
    env["HF_HOME"] = os.path.join(PROJECT_DIR, ".hf_cache")
    env["HF_HUB_OFFLINE"] = "1"
    return env


def train_cmd(domain, fold, epochs, device):
    tag = f"fold{fold}"
    return [PY, os.path.join(PROJECT_DIR, "src", "train_absa.py"),
            "--domain", domain, "--tag", tag,
            "--train-file", os.path.join(DATA_DIR, f"{domain}_fold{fold}_train.jsonl"),
            "--test-file", os.path.join(DATA_DIR, f"{domain}_fold{fold}_test.jsonl"),
            "--epochs", str(epochs), "--device", device]


def eval_cmd(domain, fold, device):
    tag = f"fold{fold}_official"
    ckpt = os.path.join(OUT_DIR, f"{DOMAIN_TAG[domain]}__fold{fold}", "ckpt.pt")
    return [PY, os.path.join(PROJECT_DIR, "src", "train_absa.py"),
            "--domain", domain, "--tag", tag, "--eval-only", "--ckpt", ckpt,
            "--train-file", os.path.join(DATA_DIR, f"{domain}_fold{fold}_train.jsonl"),
            "--test-file", os.path.join(DATA_DIR, f"{domain}_officialtest.jsonl"),
            "--device", device]


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect_fold(domain, fold):
    """取该折最后一轮的极性指标 + 官方测试集 ATE。"""
    run_dir = os.path.join(OUT_DIR, f"{DOMAIN_TAG[domain]}__fold{fold}")
    hist = read_json(os.path.join(run_dir, "history.json"))
    last = hist["history"][-1]
    rec = {"fold": fold, "epoch": last["epoch"],
           "ate_f1_cv": last["ate_f1"], "aspect_f1_cv": last["aspect_f1"],
           "has_polarity_gold": last.get("has_polarity_gold", True)}

    ev_path = os.path.join(OUT_DIR, f"{DOMAIN_TAG[domain]}__fold{fold}_official",
                           "eval.json")
    if os.path.exists(ev_path):
        ev = read_json(ev_path)
        rec["ate_f1_official"] = ev["ate_f1"]
        rec["n_official_sent"] = ev.get("n_sentences")
    return rec


def agg(values):
    if not values:
        return None
    if len(values) == 1:
        return {"mean": values[0], "std": 0.0, "n": 1}
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values), "n": len(values)}


def summarize(domain, records):
    cv = [r for r in records if r.get("has_polarity_gold")]
    return {
        "domain": domain,
        "folds": records,
        "aspect_f1_cv": agg([r["aspect_f1_cv"] for r in cv]),
        "ate_f1_cv": agg([r["ate_f1_cv"] for r in cv]),
        "ate_f1_official": agg([r["ate_f1_official"] for r in records
                                if "ate_f1_official" in r]),
        "note": "官方测试集无极性金标注，Aspect-F1 为训练集交叉验证口径",
    }


def write_results(summary):
    os.makedirs(RESULT_DIR, exist_ok=True)
    for dom, s in summary.items():
        with open(os.path.join(RESULT_DIR, f"eval_{dom}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=2)


def print_summary(summary):
    def fmt(a, nd=4):
        return f"{a['mean']:.{nd}f} ± {a['std']:.{nd}f}" if a else "—"

    head = (f"{'domain':<12}{'Aspect-F1(5折)':>20}{'ATE-F1(5折)':>20}"
            f"{'ATE-F1(官方)':>18}")
    print("\n" + head)
    print("-" * len(head))
    for dom, s in summary.items():
        print(f"{dom:<12}{fmt(s['aspect_f1_cv']):>20}{fmt(s['ate_f1_cv']):>20}"
              f"{fmt(s['ate_f1_official']):>18}")


def main():
    parser = argparse.ArgumentParser(description="ABSA 双口径评测")
    parser.add_argument("--domain", choices=["restaurant", "laptop", "all"],
                        default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--start-fold", type=int, default=1,
                        help="从第几折开始跑；已完成的折会自动纳入汇总，不重训")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    args = parser.parse_args()

    domains = list(DOMAIN_TAG) if args.domain == "all" else [args.domain]
    missing = [f"{d}_fold1_train.jsonl" for d in domains
               if not os.path.exists(os.path.join(DATA_DIR, f"{d}_fold1_train.jsonl"))]
    if missing:
        print(f"缺少折数据 {missing}，请先运行 scripts/prepare_semeval.py --folds {args.folds}")
        return 1

    summary = {}
    for dom in domains:
        records = []
        for k in range(args.start_fold, args.folds + 1):
            tc = train_cmd(dom, k, args.epochs, args.device)
            ec = eval_cmd(dom, k, args.device)
            if args.dry_run:
                print("[train]", " ".join(tc[1:]))
                print("[eval ]", " ".join(ec[1:]))
                continue
            print(f"\n===== {dom} fold{k} / train =====")
            if subprocess.run(tc, cwd=PROJECT_DIR, env=run_env()).returncode != 0:
                print(f"训练失败，跳过 {dom} fold{k}")
                continue
            print(f"===== {dom} fold{k} / official eval =====")
            subprocess.run(ec, cwd=PROJECT_DIR, env=run_env())
            records.append(collect_fold(dom, k))
        if not args.dry_run:
            # 把此前批次已跑完的折一并纳入，支持断点续跑而不重训
            done = {r["fold"] for r in records}
            for k in range(1, args.folds + 1):
                if k in done:
                    continue
                run_dir = os.path.join(OUT_DIR, f"{DOMAIN_TAG[dom]}__fold{k}")
                if os.path.exists(os.path.join(run_dir, "history.json")):
                    records.append(collect_fold(dom, k))
            records.sort(key=lambda r: r["fold"])
            if records:
                summary[dom] = summarize(dom, records)

    if args.dry_run:
        print(f"\n共 {len(domains) * (args.folds - args.start_fold + 1) * 2} "
              f"条命令（训练 + 评测各半）")
        return 0

    if summary:
        write_results(summary)
        print_summary(summary)
        print(f"\n结果目录: {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
