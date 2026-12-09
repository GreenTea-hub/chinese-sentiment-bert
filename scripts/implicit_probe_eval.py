# -*- coding: utf-8 -*-
"""隐式情感探针集评测。

开题 6.4「重点验证隐式方面的处理能力」与进展报告「复杂表达识别」。探针集
50 条（正负各半），刻意不含显性情感词，靠事实陈述暗示态度。评测三模型 +
词典法在探针集上的准确率，并统计探针句在 NTUSD 词表上的命中率（应接近 0，
证明这些句子确实是"隐式"而非换了说法的显式情感词）。

用法：
    .venv\\Scripts\\python.exe scripts/implicit_probe_eval.py --device cuda
"""

import argparse
import json
import os
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import DATA_DIR  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402

PROBE = os.path.join(PROJECT_DIR, "assets", "implicit_probe.jsonl")
OUT = os.path.join(PROJECT_DIR, "results", "implicit_probe.json")
LEX_DIR = os.path.join(PROJECT_DIR, "assets", "lexicon")


def lexicon_hitrate(items):
    """统计探针句在 NTUSD 情感词表上的命中率（命中词数 / 总词数）。"""
    import jieba
    pos = set(open(os.path.join(LEX_DIR, "NTUSD_positive_simplified.txt"),
                   encoding="utf-8").read().split())
    neg = set(open(os.path.join(LEX_DIR, "NTUSD_negative_simplified.txt"),
                   encoding="utf-8").read().split())
    words = lex = 0
    hit_sentences = 0
    for it in items:
        toks = jieba.lcut(it["text"])
        h = [w for w in toks if w in pos or w in neg]
        words += len(toks)
        lex += len(h)
        if h:
            hit_sentences += 1
    return {"total_tokens": words, "emotion_tokens": lex,
            "emotion_ratio": round(lex / words, 4),
            "sentences_with_emotion_word": hit_sentences,
            "total_sentences": len(items)}


def eval_model(model_name, items, device):
    from evaluate import load_ckpt, build_model, predict_labels
    ckpt = load_ckpt(model_name, "chnsenticorp")
    model = build_model(model_name, ckpt)
    y_true = [ckpt["label_to_idx"][it["label_id"]] for it in items]
    y_pred = predict_labels(model, items, model_name, ckpt, device)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    # 分开统计正负类准确率
    pos_idx = [i for i, y in enumerate(y_true) if y == 1]
    neg_idx = [i for i, y in enumerate(y_true) if y == 0]
    pos_acc = sum(y_pred[i] == 1 for i in pos_idx) / len(pos_idx)
    neg_acc = sum(y_pred[i] == 0 for i in neg_idx) / len(neg_idx)
    return {"model": model_name, "accuracy": round(acc, 4),
            "positive_acc": round(pos_acc, 4),
            "negative_acc": round(neg_acc, 4)}


def eval_lexicon(items):
    from models import lexicon as L
    L.enable_external_lexicon()
    correct = 0
    decided = 0
    for it in items:
        label, score = L.predict(it["text"])
        if label == "neutral":
            continue  # 词典法无法判定的样本不计入分母
        decided += 1
        correct += int(label == it["label"])
    return {"model": "lexicon(NTUSD)", "accuracy": round(correct / decided, 4) if decided else None,
            "decided": decided,
            "positive_acc": None, "negative_acc": None}


def main():
    parser = argparse.ArgumentParser(description="隐式情感探针评测")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    items = read_jsonl(PROBE)
    print(f"探针集 {len(items)} 条")
    hit = lexicon_hitrate(items)
    print(f"NTUSD 情感词命中: {hit['emotion_tokens']}/{hit['total_tokens']} "
          f"({hit['emotion_ratio']:.2%})，命中句 {hit['sentences_with_emotion_word']}/{hit['total_sentences']}")

    rows = []
    for m in ("textcnn", "bilstm", "bert"):
        r = eval_model(m, items, device)
        rows.append(r)
        print(f"  {m:<10} Acc {r['accuracy']:.4f} "
              f"(正 {r['positive_acc']:.4f} / 负 {r['negative_acc']:.4f})")
    try:
        r = eval_lexicon(items)
        rows.append(r)
        print(f"  {r['model']:<10} Acc {r['accuracy']:.4f}")
    except Exception as e:
        print(f"  词典法跳过: {e}")

    out = {"probe_size": len(items), "lexicon_hitrate": hit, "models": rows}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"结果: {OUT}")


if __name__ == "__main__":
    main()
