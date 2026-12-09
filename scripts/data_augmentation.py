# -*- coding: utf-8 -*-
"""数据增强实验：随机删词 / 词序交换 / 少数类过采样。

进展报告「复杂表达识别…拟通过数据增强」要求。三种策略分别在 ChnSentiCorp
训练集上增强，用同一模型结构与 seed 训练，在原始测试集上评测，与基线对比。

独立脚本，复用 src/train.py 的数据与训练函数，不修改主入口，基线权重不受影响。

用法（在项目根目录）：
    .venv\\Scripts\\python.exe scripts/data_augmentation.py --strategy delete --model textcnn --device cuda
    .venv\\Scripts\\python.exe scripts/data_augmentation.py --strategy all --model textcnn --device cuda
"""

import argparse
import collections
import json
import os
import random
import sys

import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import (  # noqa: E402
    DROPOUT, EVAL_BATCH_SIZE, LEARNING_RATE, MAX_SEQ_LEN,
    NUM_EPOCHS, OUTPUT_DIR, PRETRAINED_MODEL_NAME, SEED, TRAIN_BATCH_SIZE,
)
from data.dataset import read_jsonl  # noqa: E402
from train import build_vocab, make_ds, tokenize_texts, train_model  # noqa: E402
from evaluate import predict_labels  # noqa: E402
from utils.metrics import evaluate_classification  # noqa: E402

OUT_JSON = os.path.join(PROJECT_DIR, "results", "data_augmentation.json")


def augment_delete(text, p=0.15):
    """随机删词：jieba 分词后以概率 p 丢弃每个词（保留至少 3 词）。"""
    import jieba
    words = jieba.lcut(text)
    if len(words) <= 3:
        return text
    kept = [w for w in words if random.random() > p]
    return "".join(kept) if len(kept) >= 3 else text


def augment_swap(text):
    """词序交换：随机交换一对相邻词（模拟轻微语序变化）。"""
    import jieba
    words = jieba.lcut(text)
    if len(words) < 4:
        return text
    i = random.randint(0, len(words) - 2)
    words[i], words[i + 1] = words[i + 1], words[i]
    return "".join(words)


def augment_oversample(train):
    """少数类过采样：复制少数类样本，使两类数量接近多数类。"""
    cnt = collections.Counter(it["label_id"] for it in train)
    if len(cnt) < 2:
        return []
    majority = max(cnt.values())
    extra = []
    for label, n in cnt.items():
        need = majority - n
        pool = [it for it in train if it["label_id"] == label]
        for _ in range(need):
            extra.append(dict(random.choice(pool)))
    return extra


def build_augmented(train, strategy):
    """返回增强后的训练样本列表（原样本 + 增强样本）。"""
    aug = list(train)
    if strategy in ("delete", "all"):
        aug += [{"text": augment_delete(it["text"]), "label": it["label"],
                 "label_id": it["label_id"]} for it in train]
    if strategy in ("swap", "all"):
        aug += [{"text": augment_swap(it["text"]), "label": it["label"],
                 "label_id": it["label_id"]} for it in train]
    if strategy in ("oversample", "all"):
        aug += augment_oversample(train)
    return aug


def run(strategy, model_name, device, epochs, seed_offset):
    random.seed(SEED + seed_offset)
    torch.manual_seed(SEED + seed_offset)

    from config import DATA_DIR
    base = os.path.join(DATA_DIR, "processed", "chnsenticorp")
    train = read_jsonl(os.path.join(base, "train.jsonl"))
    val = read_jsonl(os.path.join(base, "val.jsonl"))
    test = read_jsonl(os.path.join(base, "test.jsonl"))
    label_ids = sorted({it["label_id"] for it in train + val})
    label_to_idx = {v: i for i, v in enumerate(label_ids)}
    num_labels = len(label_ids)

    aug_train = build_augmented(train, strategy)
    print(f"[{strategy}/{model_name}] 训练 {len(train)} -> {len(aug_train)} 条")

    if model_name == "bert":
        from models.bert_sentiment import BertSentiment, get_bert_tokenizer
        tokenizer = get_bert_tokenizer(PRETRAINED_MODEL_NAME)

        def encode(items):
            enc = tokenizer([it["text"] for it in items],
                            padding="max_length", truncation=True,
                            max_length=MAX_SEQ_LEN, return_tensors="pt")
            return enc["input_ids"].numpy().tolist()

        train_ds = make_ds(aug_train, encode(aug_train), label_to_idx)
        val_ds = make_ds(val, encode(val), label_to_idx)
        model = BertSentiment(pretrained_name=PRETRAINED_MODEL_NAME,
                              num_labels=num_labels, dropout=DROPOUT)
        vocab = None
        ckpt_meta = {"pretrained": PRETRAINED_MODEL_NAME,
                     "max_len": MAX_SEQ_LEN, "vocab": None}
    else:
        from models.textcnn import TextCNN
        from models.bilstm import BiLSTM
        vocab = build_vocab([it["text"] for it in aug_train + val])
        train_ds = make_ds(aug_train, tokenize_texts(
            [it["text"] for it in aug_train], vocab, MAX_SEQ_LEN), label_to_idx)
        val_ds = make_ds(val, tokenize_texts(
            [it["text"] for it in val], vocab, MAX_SEQ_LEN), label_to_idx)
        if model_name == "textcnn":
            model = TextCNN(vocab_size=len(vocab), num_labels=num_labels,
                            dropout=DROPOUT, max_len=MAX_SEQ_LEN)
        else:
            model = BiLSTM(vocab_size=len(vocab), num_labels=num_labels,
                           dropout=DROPOUT, max_len=MAX_SEQ_LEN)
        ckpt_meta = {"pretrained": None, "max_len": MAX_SEQ_LEN, "vocab": vocab}

    best_state, best_acc, history = train_model(
        model, train_ds, val_ds, epochs=epochs, lr=LEARNING_RATE, device=device,
        batch_size=TRAIN_BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE)
    model.load_state_dict(best_state)
    ckpt_meta.update({"num_labels": num_labels, "label_to_idx": label_to_idx,
                      "state_dict": best_state})
    y_true = [label_to_idx[it["label_id"]] for it in test]
    y_pred = predict_labels(model, test, model_name, ckpt_meta, device)
    res = evaluate_classification(y_true, y_pred,
                                  labels=[str(i) for i in range(num_labels)])
    print(f"[{strategy}/{model_name}] test Acc {res['accuracy']:.4f} "
          f"Macro-F1 {res['macro_f1']:.4f}")
    return {"strategy": strategy, "model": model_name,
            "train_size": len(train), "aug_size": len(aug_train),
            "best_val_acc": round(best_acc, 4),
            "accuracy": round(res["accuracy"], 4),
            "macro_f1": round(res["macro_f1"], 4),
            "history": history}


def main():
    parser = argparse.ArgumentParser(description="数据增强实验")
    parser.add_argument("--strategy", choices=["delete", "swap", "oversample", "all"],
                        required=True)
    parser.add_argument("--model", choices=["textcnn", "bilstm", "bert"],
                        required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    result = run(args.strategy, args.model, device, args.epochs,
                 seed_offset={"delete": 1, "swap": 2, "oversample": 3, "all": 4}[args.strategy])

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    rows = []
    if os.path.exists(OUT_JSON):
        rows = json.load(open(OUT_JSON, encoding="utf-8"))
    rows = [r for r in rows if not (r["strategy"] == result["strategy"]
                                    and r["model"] == result["model"])]
    rows.append(result)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"结果: {OUT_JSON}")


if __name__ == "__main__":
    main()
