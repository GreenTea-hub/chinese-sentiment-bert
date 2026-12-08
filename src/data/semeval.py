# -*- coding: utf-8 -*-
"""SemEval-2014 Task 4 官方 XML 解析（保留完整极性标注与字符偏移）。

与 src/data/preprocess.py 的分工：
- preprocess.py 走 ModelScope 的中间 JSONL，测试集只有句子文本、无任何标注；
- 本模块直接解析官方 XML，保留 aspectTerm 的 term / from / to / polarity，
  供方面抽取与方面极性两类评测使用。

数据口径（重要，直接影响结果解读）：
- 训练集 `Restaurants_Train_v2.xml` / `Laptop_Train_v2.xml`：
  3041 / 3045 句，3693 / 2358 个方面，**全部带 polarity 与 from/to 偏移**；
- 测试集官方只发布到 PhaseB（`Restaurants_Test_Data_phaseB.xml` /
  `Laptops_Test_Data_phaseB.xml`）：800 句，1134 / 654 个方面，带 from/to，
  **不含 polarity**。带极性的 gold 测试标注受 META-SHARE 学术非商业许可
  限制、禁止再分发，无法获取。
- 因此：官方测试集只能评方面抽取（SB1 / ATE-F1）；方面极性（SB2）只能在
  训练集上做交叉验证，见 scripts/prepare_semeval.py 的 --folds 参数。

用法：
    import sys; sys.path.insert(0, "src")
    from data.semeval import load_train, load_official_test, check_offsets
"""

import os
import xml.etree.ElementTree as ET

from config import PROJECT_DIR

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw", "semeval2014")

# 官方文件名在单复数上并不统一（Restaurants_ 与 Laptop_ / Laptops_），显式列出
_TRAIN_FILES = {
    "restaurant": "Restaurants_Train_v2.xml",
    "laptop": "Laptop_Train_v2.xml",
}
_TEST_FILES = {
    "restaurant": "Restaurants_Test_Data_phaseB.xml",
    "laptop": "Laptops_Test_Data_phaseB.xml",
}
DOMAINS = tuple(_TRAIN_FILES)


def _parse(path):
    """解析单个 XML，返回 [{id, text, terms:[{term,start,end,polarity}]}]。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到标注文件: {path}")
    root = ET.parse(path).getroot()
    records = []
    for sent in root.findall("sentence"):
        text_el = sent.find("text")
        text = (text_el.text or "") if text_el is not None else ""
        terms = []
        for t in sent.findall(".//aspectTerm"):
            start = t.get("from")
            end = t.get("to")
            terms.append({
                "term": t.get("term"),
                "start": int(start) if start is not None else None,
                "end": int(end) if end is not None else None,
                "polarity": t.get("polarity"),  # PhaseB 测试集为 None
            })
        records.append({"id": sent.get("id"), "text": text, "terms": terms})
    return records


def load_train(domain):
    """训练集，带 polarity 与偏移。"""
    if domain not in DOMAINS:
        raise ValueError(f"domain 必须是 {DOMAINS} 之一")
    return _parse(os.path.join(RAW_DIR, _TRAIN_FILES[domain]))


def load_official_test(domain):
    """官方测试集（PhaseB），带偏移但 polarity 为 None。"""
    if domain not in DOMAINS:
        raise ValueError(f"domain 必须是 {DOMAINS} 之一")
    return _parse(os.path.join(RAW_DIR, _TEST_FILES[domain]))


def check_offsets(records):
    """校验 text[start:end] 是否等于 term。

    官方标注按字符索引，若解析端与标注端的编码/空白处理不一致，这里会暴露出来。
    返回 (总方面数, 不匹配数, 不匹配样例)。
    """
    total = bad = 0
    samples = []
    for r in records:
        for t in r["terms"]:
            total += 1
            if t["start"] is None or t["end"] is None:
                bad += 1
                samples.append((r["text"], t["term"], None))
                continue
            if r["text"][t["start"]:t["end"]] != t["term"]:
                bad += 1
                if len(samples) < 5:
                    samples.append((r["text"], t["term"],
                                    r["text"][t["start"]:t["end"]]))
    return total, bad, samples


def to_jsonl_records(records, keep_polarity=True):
    """转成项目内统一的 JSONL 记录格式。"""
    out = []
    for r in records:
        aspects = []
        for t in r["terms"]:
            item = {"term": t["term"], "start": t["start"], "end": t["end"]}
            item["polarity"] = t["polarity"] if keep_polarity else None
            aspects.append(item)
        out.append({"id": r["id"], "text": r["text"], "aspects": aspects})
    return out


def stats(domain):
    """返回该 domain 训练集/测试集的规模统计，便于写进报告数据表。"""
    tr, te = load_train(domain), load_official_test(domain)
    tr_terms = sum(len(r["terms"]) for r in tr)
    te_terms = sum(len(r["terms"]) for r in te)
    tr_pol = sum(1 for r in tr for t in r["terms"] if t["polarity"])
    te_pol = sum(1 for r in te for t in r["terms"] if t["polarity"])
    return {
        "domain": domain,
        "train_sentences": len(tr), "train_terms": tr_terms,
        "train_with_polarity": tr_pol,
        "test_sentences": len(te), "test_terms": te_terms,
        "test_with_polarity": te_pol,
    }
