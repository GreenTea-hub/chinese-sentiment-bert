# -*- coding: utf-8 -*-
"""ABSA 联合训练入口（SemEval-2014：Restaurant / Laptop）。

联合训练 BERT（共享编码）+ 方面抽取（BIO）+ 方面情感分类（4 极性）。

用法：
    .venv\\Scripts\\python.exe src/train_absa.py --domain restaurant
    .venv\\Scripts\\python.exe src/train_absa.py --domain laptop --epochs 5
    .venv\\Scripts\\python.exe src/train_absa.py --domain restaurant --tag base

产物：
    指定 --tag 时写入 outputs/absa/{domain}__{tag}/（ckpt.pt + history.json），
    同一 domain 下的多组实验互不覆盖；不带 --tag 时沿用 outputs/absa_joint_{domain}.pt。

评测输出（对应开题报告 4.3）：
    - ATE-F1：方面抽取的 P/R/F1（token span 完全匹配）
    - 情感分类 Accuracy（仅对抽取正确的方面）
    - Aspect-level F1（抽取正确且极性正确）
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    DATA_DIR,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    MAX_SEQ_LEN,
    NUM_EPOCHS,
    OUTPUT_DIR,
    SEED,
    TRAIN_BATCH_SIZE,
)
from data.dataset import read_jsonl  # noqa: E402
from models.absa_joint import BertAbsaJoint  # noqa: E402

# SemEval-2014 方面极性 -> id
POLARITY_TO_ID = {"positive": 0, "negative": 1, "neutral": 2, "conflict": 3}
ID_TO_POLARITY = {v: k for k, v in POLARITY_TO_ID.items()}

EN_BERT = "bert-base-uncased"


# ---------------------------------------------------------------------------
# 数据准备：把 JSONL（text + aspects）转成 token 级 BIO + span 情感标签
# ---------------------------------------------------------------------------

def char_span_to_token_span(start, end, offsets):
    """按官方字符偏移把 aspect term 映射到 token 范围（end 含）。

    优先于按字符串查找：同一个 term 在句中多次出现时，字符串查找只会命中第一次
    出现的位置，而官方偏移给出的是标注者实际指的跨度。
    """
    ts = te = None
    for i, (cs, ce) in enumerate(offsets):
        if cs == 0 and ce == 0:   # 特殊 token
            continue
        if ts is None and cs <= start < ce:
            ts = i
        if cs < end <= ce:
            te = i + 1
            break
    if ts is None:
        return None
    if te is None:
        te = len([1 for o in offsets if o != (0, 0)])
    return ts, te


class AbsaSample:
    """一个句子的训练样本。"""

    def __init__(self, input_ids, attention_mask, bio_labels, aspect_spans,
                 aspect_polarities):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.bio_labels = bio_labels          # (L,) 0=B 1=I 2=O
        self.aspect_spans = aspect_spans      # list of (s, e)
        self.aspect_polarities = aspect_polarities  # list of int


def term_to_token_span(text, term, offsets):
    """把 aspect term 的字符范围映射到 token 范围（基于 offset mapping）。

    offsets: tokenizer 返回的 offset_mapping 列表 [(cs, ce), ...]
    返回 (token_start, token_end)（end 含）；找不到返回 None。
    """
    s = text.find(term)
    if s < 0:
        return None
    e = s + len(term)
    ts = te = None
    for i, (cs, ce) in enumerate(offsets):
        if cs == 0 and ce == 0:   # 特殊 token
            continue
        if ts is None and cs <= s < ce:
            ts = i
        if cs < e <= ce:
            te = i + 1
            break
    if ts is not None and te is None and e <= offsets[-1][1]:
        te = len([1 for o in offsets if o != (0, 0)])
    if ts is None:
        # 兜底：找不到则跳过该 aspect
        return None
    return ts, te


def prepare_absa_dataset(items, tokenizer, max_len):
    """把 JSONL 样本转成 AbsaSample 列表。"""
    samples = []
    for it in items:
        text = it["text"]
        enc = tokenizer(text, max_length=max_len, truncation=True,
                        return_offsets_mapping=True)
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        attention = [1 if o != (0, 0) else 0 for o in offsets]

        # 计算每个 token 的 BIO 标签
        bio = [2] * len(input_ids)   # 默认 O
        spans = []
        pols = []
        for asp in it["aspects"]:
            term, pol = asp["term"], asp["polarity"]
            # 极性缺失（如官方测试集 PhaseB）记为 -1：训练时被 ignore_index 跳过，
            # 评测时不计入极性指标。不能默认成"中性"，否则等于伪造 gold 标签。
            pol_id = -1 if pol is None else POLARITY_TO_ID.get(pol, 2)
            if asp.get("start") is not None and asp.get("end") is not None:
                span = char_span_to_token_span(asp["start"], asp["end"], offsets)
            else:
                span = term_to_token_span(text, term, offsets)
            if span is None:
                continue
            ts, te = span
            if te <= ts:
                continue
            bio[ts] = 0               # B
            for i in range(ts + 1, te):
                bio[i] = 1            # I
            spans.append((ts, te))
            pols.append(pol_id)

        # 补齐到 max_len
        pad_len = max_len - len(input_ids)
        if pad_len > 0:
            input_ids = input_ids + [0] * pad_len
            attention = attention + [0] * pad_len
            bio = bio + [2] * pad_len

        samples.append(AbsaSample(input_ids, attention, bio, spans, pols))
    return samples


class AbsaDataset(Dataset):
    def __init__(self, samples, max_spans=8):
        self.samples = samples
        self.max_spans = max_spans

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        span_t = torch.zeros((self.max_spans, 2), dtype=torch.long)
        pol_t = torch.full((self.max_spans,), -1, dtype=torch.long)
        for j, (a, b) in enumerate(s.aspect_spans[:self.max_spans]):
            span_t[j, 0], span_t[j, 1] = a, b
            pol_t[j] = s.aspect_polarities[j]
        return {
            "input_ids": torch.tensor(s.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(s.attention_mask, dtype=torch.long),
            "bio_labels": torch.tensor(s.bio_labels, dtype=torch.long),
            "aspect_spans": span_t,
            "aspect_polarities": pol_t,
        }


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def train_absa(model, train_ds, val_ds, epochs, lr, device, batch_size,
               use_polarity=True):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # B/I/O 类别加权：B/I 极少（序列标注类别不平衡），加重其损失贡献
    extract_loss = nn.CrossEntropyLoss(
        weight=torch.tensor([10.0, 10.0, 1.0], device=device))
    polarity_loss = nn.CrossEntropyLoss(ignore_index=-1)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    history = []
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        model.train()
        tot_e, tot_p, n = 0.0, 0.0, 0
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio = batch["bio_labels"].to(device)
            spans = batch["aspect_spans"].to(device)
            pols = batch["aspect_polarities"].to(device)
            optimizer.zero_grad()
            ex_logits, pol_logits = model(ids, mask, aspect_spans=spans)
            l1 = extract_loss(ex_logits.view(-1, 3), bio.view(-1))
            if pol_logits is not None and use_polarity:
                l2 = polarity_loss(pol_logits, pols[pols >= 0])
            else:
                l2 = torch.tensor(0.0, device=device)
            loss = l1 + l2
            loss.backward()
            optimizer.step()
            tot_e += l1.item()
            tot_p += l2.item()
            n += 1
        val_metrics = eval_absa(model, val_ds, device)
        epoch_sec = round(time.time() - t_epoch, 1)
        history.append({"epoch": epoch, "extract_loss": round(tot_e / n, 4),
                        "polarity_loss": round(tot_p / n, 4),
                        "epoch_sec": epoch_sec, **val_metrics})
        print(f"epoch {epoch}/{epochs} | E-loss {tot_e/n:.4f} P-loss {tot_p/n:.4f}"
              f" | val ATE-F1 {val_metrics['ate_f1']:.4f}"
              f" | val Aspect-F1 {val_metrics['aspect_f1']:.4f}"
              f" | {epoch_sec:.1f}s")
    return history


@torch.no_grad()
def eval_absa(model, dataset, device):
    """评测：ATE-F1（span 完全匹配）、情感 Accuracy、Aspect-level F1。

    注意：return_spans 解码只支持单样本，故 batch_size=1 逐条评测。
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    pred_spans_all, pred_pols_all = [], []
    gold_spans_all, gold_pols_all = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        ex_logits, pol_logits = model(ids, mask, return_spans=True)
        pred = ex_logits.argmax(dim=-1).cpu()[0]  # (L,)
        L = int(mask[0].sum().item())
        tags = pred[:L].tolist()
        spans, cur = [], None
        for i, t in enumerate(tags):
            if t == 0:
                cur = i
            elif t == 2 and cur is not None:
                spans.append((cur, i))
                cur = None
        if cur is not None:
            spans.append((cur, L))
        if pol_logits is not None:
            pred_pols = pol_logits.argmax(dim=-1).cpu().tolist()[:len(spans)]
        else:
            pred_pols = []
        pred_spans_all.append(spans)
        pred_pols_all.append(pred_pols)
        sample = dataset.samples[len(pred_spans_all) - 1]
        gold_spans_all.append(sample.aspect_spans)
        gold_pols_all.append(sample.aspect_polarities)
    has_polarity = any(p >= 0 for pols in gold_pols_all for p in pols)
    metrics = compute_aspect_metrics(pred_spans_all, gold_spans_all,
                                     pred_pols_all,
                                     gold_pols_all if has_polarity else None)
    # 标记 gold 是否含极性。官方测试集（PhaseB）不含极性，此时 aspect_f1
    # 退化为 ate_f1，下游不得把它当极性指标使用。
    metrics["has_polarity_gold"] = has_polarity
    return metrics


def compute_aspect_metrics(pred_spans, gold_spans, pred_pols=None,
                           gold_pols=None):
    """计算 ATE 与 Aspect-level 指标（token span 完全匹配）。

    ATE-F1 只要求方面 span 抽对；Aspect-level F1 要求 span 与极性同时正确。
    未提供极性时（如仅有抽取结果），aspect_f1 退化为 ate_f1。
    """
    n_pred = sum(len(s) for s in pred_spans)
    n_gold = sum(len(s) for s in gold_spans)
    n_correct = 0
    for ps, gs in zip(pred_spans, gold_spans):
        gset = set(gs)
        for p in ps:
            if p in gset:
                n_correct += 1
    p = n_correct / n_pred if n_pred else 0.0
    r = n_correct / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    result = {"ate_precision": round(p, 4), "ate_recall": round(r, 4),
              "ate_f1": round(f1, 4)}
    if pred_pols is not None and gold_pols is not None:
        n_correct_pair = 0
        for ps, pp, gs, gp in zip(pred_spans, pred_pols, gold_spans, gold_pols):
            gmap = {}
            for s, pl in zip(gs, gp):
                gmap.setdefault(s, set()).add(pl)
            for s, pl in zip(ps, pp):
                if pl in gmap.get(s, ()):
                    n_correct_pair += 1
        ap = n_correct_pair / n_pred if n_pred else 0.0
        ar = n_correct_pair / n_gold if n_gold else 0.0
        af1 = 2 * ap * ar / (ap + ar) if (ap + ar) else 0.0
        result.update({"aspect_precision": round(ap, 4),
                       "aspect_recall": round(ar, 4),
                       "aspect_f1": round(af1, 4)})
    else:
        result["aspect_f1"] = round(f1, 4)
    return result


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ABSA 联合训练（SemEval-2014）")
    parser.add_argument("--domain", choices=["restaurant", "laptop"],
                        default="restaurant")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tag", default=None,
                        help="实验标识（base / no_pol / freeze6 / lr1e-5 等），"
                             "用于区分同一 domain 下的多次运行产物")
    parser.add_argument("--train-file", default=None,
                        help="指定训练 JSONL；与 --test-file 同时给出时跳过内部 8:2 划分")
    parser.add_argument("--test-file", default=None,
                        help="指定评测 JSONL（如官方 PhaseB 测试集、交叉验证折）")
    parser.add_argument("--eval-only", action="store_true",
                        help="只加载 --ckpt 做评测，不训练")
    parser.add_argument("--ckpt", default=None,
                        help="--eval-only 使用的权重路径")
    parser.add_argument("--no-polarity", action="store_true",
                        help="消融：训练时不使用极性监督，只学方面抽取")
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="消融：冻结编码器前 N 层")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ABSA 联合训练 | domain={args.domain} | device={device}")

    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)
    base = os.path.join(DATA_DIR, "processed", "semeval2014")
    domain_tag = "rest" if args.domain == "restaurant" else "laptop"
    run_id = domain_tag if not args.tag else f"{domain_tag}__{args.tag}"
    if args.train_file or args.test_file:
        if not (args.train_file and args.test_file):
            parser.error("--train-file 与 --test-file 需要同时给出")
        train_items = read_jsonl(args.train_file)
        test_items = read_jsonl(args.test_file)
        print(f"train {len(train_items)} 句 <- {args.train_file}")
        print(f"test  {len(test_items)} 句 <- {args.test_file}")
    else:
        train_items = read_jsonl(
            os.path.join(base, f"semeval2014_{domain_tag}_train.jsonl"))
        # 默认口径：训练集内 8:2 划分。官方 PhaseB 测试集不含极性标注，
        # 保留该口径用于极性类指标；方面抽取可改用官方测试集（--test-file）。
        rng = random.Random(SEED)
        train_items = list(train_items)
        rng.shuffle(train_items)
        split = int(len(train_items) * 0.8)
        train_items, test_items = train_items[:split], train_items[split:]
        print(f"train {len(train_items)} 句 | test {len(test_items)} 句"
              f"（训练集 8:2 划分）")

    test_samples = prepare_absa_dataset(test_items, tokenizer, MAX_SEQ_LEN)
    val_ds = AbsaDataset(test_samples)

    if args.eval_only:
        if not args.ckpt:
            parser.error("--eval-only 需要同时给出 --ckpt")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = BertAbsaJoint(pretrained_name=ckpt.get("pretrained", EN_BERT),
                              num_polarities=4)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        metrics = eval_absa(model, val_ds, device)
        run_dir = os.path.join(OUTPUT_DIR, "absa", run_id)
        os.makedirs(run_dir, exist_ok=True)
        eval_path = os.path.join(run_dir, "eval.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "ckpt": args.ckpt,
                       "test_file": args.test_file,
                       "n_sentences": len(test_items), **metrics},
                      f, ensure_ascii=False, indent=2)
        msg = f"ATE-F1 {metrics['ate_f1']:.4f}"
        if metrics.get("has_polarity_gold"):
            msg += f" | Aspect-F1 {metrics['aspect_f1']:.4f}"
        else:
            msg += " | 测试集无极性金标注，不报 Aspect-F1"
        print(msg)
        print(f"评测结果: {eval_path}")
        return

    train_samples = prepare_absa_dataset(train_items, tokenizer, MAX_SEQ_LEN)
    train_ds = AbsaDataset(train_samples)

    model = BertAbsaJoint(pretrained_name=EN_BERT, num_polarities=4)
    if args.freeze_layers:
        for p in model.backbone.encoder.layer[:args.freeze_layers].parameters():
            p.requires_grad = False
        print(f"已冻结编码器前 {args.freeze_layers} 层")

    history = train_absa(model, train_ds, val_ds, epochs=args.epochs,
                         lr=args.lr, device=device,
                         batch_size=args.batch_size,
                         use_polarity=not args.no_polarity)

    payload = {
        "state_dict": model.state_dict(),
        "pretrained": EN_BERT,
        "domain": args.domain,
        "tag": args.tag,
        "run_id": run_id,
        "history": history,
        "config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "device": str(device),
            "max_seq_len": MAX_SEQ_LEN,
            "seed": SEED,
            "train_size": len(train_items),
            "test_size": len(test_items),
            "train_file": args.train_file,
            "test_file": args.test_file,
            "use_polarity": not args.no_polarity,
            "freeze_layers": args.freeze_layers,
        },
    }

    if args.tag:
        # 分次运行：每个 run 独立目录，避免同名权重被后一次实验覆盖
        run_dir = os.path.join(OUTPUT_DIR, "absa", run_id)
        os.makedirs(run_dir, exist_ok=True)
        ckpt_path = os.path.join(run_dir, "ckpt.pt")
        torch.save(payload, ckpt_path)
        hist_path = os.path.join(run_dir, "history.json")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in payload.items() if k != "state_dict"},
                      f, ensure_ascii=False, indent=2)
        print(f"已保存: {ckpt_path}")
        print(f"训练记录: {hist_path}")
    else:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        ckpt_path = os.path.join(OUTPUT_DIR, f"absa_joint_{args.domain}.pt")
        torch.save(payload, ckpt_path)
        print(f"已保存: {ckpt_path}")


if __name__ == "__main__":
    main()
