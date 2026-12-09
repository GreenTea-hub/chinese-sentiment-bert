# -*- coding: utf-8 -*-
"""隐式方面分析：对比模型在「通用/抽象方面词」与「具体方面词」上的抽取表现。

开题 6.4「重点验证隐式方面的处理能力」。隐式方面难以自动判定（同一句不同人
标注可能不同），因此采用可复现的代理口径：把 gold 方面词分两类——
  abstract 通用抽象词（place / thing / food / service / experience 等，
             高度泛化、需靠上下文才知所指，近似「隐式」）
  concrete 具体名词（waiter / pasta / bathroom 等指称明确，近似「显式」）
比较联合模型抽取头在两类 gold 方面上的 span 命中率。

评测口径：用 fold1 权重评 fold2 测试集（权重未见过 fold2 数据），避免自评。
若用默认权重 absa_joint_{domain}.pt 评 fold1_test 会是训练自评（命中率虚高到 0.99）。

用法：.venv\\Scripts\\python.exe scripts/implicit_aspect_analysis.py --device cuda
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from config import DATA_DIR, MAX_SEQ_LEN  # noqa: E402
from data.dataset import read_jsonl  # noqa: E402
from models.absa_joint import BertAbsaJoint  # noqa: E402
from train_absa import EN_BERT, AbsaDataset, prepare_absa_dataset  # noqa: E402

OUT = os.path.join(PROJECT_DIR, "results", "absa", "implicit_aspect.json")

ABSTRACT = {
    "place", "restaurant", "food", "service", "staff", "atmosphere",
    "ambience", "environment", "experience", "price", "prices", "quality",
    "time", "thing", "things", "stuff", "people", "area", "location",
    "menu", "table", "music", "decor", "interior", "setting", "vibe",
}


def decode_bio(bio_ids):
    """B=0 I=1 O=2 -> span 列表 (s, e) 含 end。"""
    spans, cur = [], None
    for i, t in enumerate(bio_ids):
        if t == 0:
            if cur is not None:
                spans.append((cur, i))
            cur = i
        elif t == 2:
            if cur is not None:
                spans.append((cur, i))
                cur = None
    if cur is not None:
        spans.append((cur, len(bio_ids)))
    return spans


def main():
    parser = argparse.ArgumentParser(description="隐式方面分析")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EN_BERT)

    report = {}
    for domain in ("restaurant", "laptop"):
        # fold1 权重评 fold2 测试集（交叉口径，权重未见过 fold2）
        fold = "rest" if domain == "restaurant" else "laptop"
        path = os.path.join(PROJECT_DIR, "outputs", "absa", f"{fold}__fold1", "ckpt.pt")
        if not os.path.exists(path):
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = BertAbsaJoint(pretrained_name=ckpt.get("pretrained", EN_BERT),
                              num_polarities=4)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()

        test = read_jsonl(os.path.join(
            DATA_DIR, "processed", "semeval2014_full", f"{domain}_fold2_test.jsonl"))
        samples = prepare_absa_dataset(test, tokenizer, MAX_SEQ_LEN)
        loader = DataLoader(AbsaDataset(samples), batch_size=16, shuffle=False)

        pred_bio = []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                # 只取抽取头 logits；return_spans=True 会触发 polarity 头，
                # 而该头当前实现只支持 batch=1，故这里直接用 BIO logits 自行解码
                logits, _ = model(ids, mask)
                pred_bio.extend(logits.argmax(dim=-1).cpu().tolist())

        stat = {"abstract": {"gold": 0, "hit": 0},
                "concrete": {"gold": 0, "hit": 0}}
        for it, s, bio in zip(test, samples, pred_bio):
            enc = tokenizer(it["text"], max_length=MAX_SEQ_LEN,
                            truncation=True, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            pred_spans = decode_bio(bio)
            asp = it["aspects"]
            if not asp:
                continue
            # 用样本里已算好的 token span（与 gold 同源，避免重复换算）
            for g, gspan in zip(asp, s.aspect_spans):
                typ = "abstract" if g["term"].lower().strip() in ABSTRACT else "concrete"
                st = stat[typ]
                st["gold"] += 1
                gs, ge = gspan
                if any(ps < ge and pe > gs for ps, pe in pred_spans):
                    st["hit"] += 1

        report[domain] = {
            k: {"gold_num": v["gold"],
                "span_hit_rate": round(v["hit"] / v["gold"], 4) if v["gold"] else None}
            for k, v in stat.items()}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
