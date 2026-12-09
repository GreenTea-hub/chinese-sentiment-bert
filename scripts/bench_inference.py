# -*- coding: utf-8 -*-
"""推理效率基准：加载耗时、参数量、单条延迟、批量吞吐。

对应开题报告"模型效率对比（推理耗时 / 模型大小）"。分类侧复用 src/evaluate.py
的模型构建与推理函数，ABSA 侧直接调联合模型的 forward。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/bench_inference.py --device cuda
    .venv\\Scripts\\python.exe scripts/bench_inference.py --only absa --device cpu
"""

import argparse
import json
import os
import sys
import time

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import MAX_SEQ_LEN, OUTPUT_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402

RESULT = os.path.join(PROJECT_DIR, "results", "bench_inference.json")
CLS_MODELS = ["textcnn", "bilstm", "bert"]
DATASETS = ["chnsenticorp", "weibo"]


def file_mb(path):
    return round(os.path.getsize(path) / 1e6, 2)


def params_m(model):
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 2)


def bench_classifier(model_name, dataset, device, n, batch):
    from evaluate import build_model, predict_labels

    path = os.path.join(OUTPUT_DIR, f"{model_name}_{dataset}.pt")
    if not os.path.exists(path):
        return None

    t0 = time.perf_counter()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(model_name, ckpt)
    model.to(device)
    load_sec = round(time.perf_counter() - t0, 3)

    items = read_jsonl(os.path.join(
        PROJECT_DIR, "data", "processed", dataset, "test.jsonl"))[:batch]
    if not items:
        return None

    predict_labels(model, items[:1], model_name, ckpt, device)  # 预热
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        predict_labels(model, items[:1], model_name, ckpt, device)
        lat.append(time.perf_counter() - t)
    lat.sort()

    # 批量计时重复多次取中位数：单次测量受调度/kernel 初始化影响可差数倍
    batch_times = []
    for _ in range(5):
        t = time.perf_counter()
        predict_labels(model, items[:batch], model_name, ckpt, device)
        batch_times.append(time.perf_counter() - t)
    batch_times.sort()
    batch_sec = batch_times[len(batch_times) // 2]

    return {
        "task": "classification", "model": model_name, "dataset": dataset,
        "device": str(device), "load_sec": load_sec,
        "params_m": params_m(model), "size_mb": file_mb(path),
        "latency_p50_ms": round(lat[len(lat) // 2] * 1000, 1),
        "latency_p90_ms": round(lat[int(len(lat) * 0.9)] * 1000, 1),
        "batch": batch,
        "throughput_sps": round(batch / batch_sec, 1) if batch_sec else None,
    }


def bench_absa(domain, device, n, batch):
    from transformers import AutoTokenizer

    from models.absa_joint import BertAbsaJoint
    from train_absa import EN_BERT, AbsaDataset, prepare_absa_dataset

    path = os.path.join(OUTPUT_DIR, f"absa_joint_{domain}.pt")
    if not os.path.exists(path):
        return None

    t0 = time.perf_counter()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BertAbsaJoint(pretrained_name=ckpt.get("pretrained", EN_BERT),
                          num_polarities=4)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    load_sec = round(time.perf_counter() - t0, 3)

    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)
    items = read_jsonl(os.path.join(
        PROJECT_DIR, "data", "processed", "semeval2014_full",
        f"{domain}_fold1_test.jsonl"))[:batch]
    if not items:
        return None
    samples = prepare_absa_dataset(items, tokenizer, MAX_SEQ_LEN)
    ids = torch.tensor([s.input_ids for s in samples], dtype=torch.long).to(device)
    mask = torch.tensor([s.attention_mask for s in samples], dtype=torch.long).to(device)

    def forward(k, spans):
        with torch.no_grad():
            return model(ids[:k], mask[:k], return_spans=spans)

    forward(1, True)  # 预热
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        forward(1, True)
        lat.append(time.perf_counter() - t)
    lat.sort()

    t = time.perf_counter()
    forward(min(batch, ids.size(0)), False)
    batch_sec = time.perf_counter() - t

    return {
        "task": "absa", "model": "absa_joint", "dataset": domain,
        "device": str(device), "load_sec": load_sec,
        "params_m": params_m(model), "size_mb": file_mb(path),
        "latency_p50_ms": round(lat[len(lat) // 2] * 1000, 1),
        "latency_p90_ms": round(lat[int(len(lat) * 0.9)] * 1000, 1),
        "batch": min(batch, ids.size(0)),
        "throughput_sps": round(min(batch, ids.size(0)) / batch_sec, 1) if batch_sec else None,
    }


def main():
    parser = argparse.ArgumentParser(description="推理效率基准")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n", type=int, default=20, help="单条延迟重复次数")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--only", choices=["all", "cls", "absa"], default="all")
    parser.add_argument("--tag", default="", help="结果文件名后缀")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("未检测到 CUDA，回退 CPU")

    rows = []
    if args.only in ("all", "cls"):
        for ds in DATASETS:
            for m in CLS_MODELS:
                r = bench_classifier(m, ds, device, args.n, args.batch)
                if r:
                    rows.append(r)
                    print(f"{r['task']:<14}{r['model']:<8}{r['dataset']:<13}"
                          f"p50 {r['latency_p50_ms']:>7.1f}ms  "
                          f"{r['throughput_sps']:>7.1f} sent/s")
    if args.only in ("all", "absa"):
        for dom in ("restaurant", "laptop"):
            r = bench_absa(dom, device, args.n, args.batch)
            if r:
                rows.append(r)
                print(f"{r['task']:<14}{r['model']:<8}{r['dataset']:<13}"
                      f"p50 {r['latency_p50_ms']:>7.1f}ms  "
                      f"{r['throughput_sps']:>7.1f} sent/s")

    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    out = RESULT if not args.tag else RESULT.replace(".json", f"{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n结果: {out}")


if __name__ == "__main__":
    main()
