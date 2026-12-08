# -*- coding: utf-8 -*-
"""服务层：模型常驻 + 统一推理接口。

为什么要这一层：
    原先 src/app.py 在每次请求里调用 predict.predict()，而 predict() 内部又调
    load_model()，等于每个 HTTP 请求都重新读一次权重（BERT 约 400MB）并重建
    整个模型。请求量一上来，几乎全部时间花在加载上。
    本模块在服务初始化时只加载一次，请求阶段只做前向计算。

ABSA 模型按需加载：它比分类模型还大，且多数请求只看整体极性，因此首次真正
需要方面级结果时才加载，之后常驻。

用法（作为库）：
    from serve import SentimentService
    svc = SentimentService(classifier="bert", dataset="chnsenticorp")
    svc.analyze("这家店很好吃，但服务很一般")

用法（作为服务）：
    .venv\\Scripts\\python.exe src/serve.py --port 5000 --model bert
"""

import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR  # noqa: E402

COMPARE_CN = {0: "消极", 1: "积极", 2: "中性"}


class SentimentService:
    """分类 + 方面级情感分析的常驻服务。"""

    def __init__(self, classifier="bert", dataset="chnsenticorp",
                 device=None, absa_domain="restaurant", with_absa=True,
                 eager_absa=False):
        self.classifier = classifier
        self.dataset = dataset
        self.absa_domain = absa_domain
        self.with_absa = with_absa
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        self._cls_model = None
        self._cls_tok = None
        self._cls_ckpt = None
        self._absa_model = None
        self._absa_tok = None
        self.load_sec = 0.0

        self._load_classifier()
        if with_absa and eager_absa:
            self.ensure_absa()

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------

    def _load_classifier(self):
        from predict import load_model

        t0 = time.perf_counter()
        model, tok, ckpt = load_model(self.classifier, self.dataset)
        model.to(self.device)
        model.eval()
        self._cls_model, self._cls_tok, self._cls_ckpt = model, tok, ckpt
        self.load_sec = round(time.perf_counter() - t0, 3)

    def ensure_absa(self):
        """按需加载 ABSA 模型，失败时静默降级为空结果。"""
        if self._absa_model is not None or not self.with_absa:
            return self._absa_model is not None
        with self._lock:
            if self._absa_model is not None:
                return True
            try:
                from predict_absa import load_absa
                model, tok = load_absa(self.absa_domain)
                model.to(self.device)
                model.eval()
                self._absa_model, self._absa_tok = model, tok
                return True
            except FileNotFoundError:
                self.with_absa = False
                return False
            except Exception as e:  # 模型损坏等非预期问题也不应打垮服务
                print(f"[serve] ABSA 加载失败，降级为仅整体情感: {e}")
                self.with_absa = False
                return False

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------

    def _encode_classifier(self, texts):
        """把文本列表转成 (ids, mask) 张量，供批量前向。"""
        if self.classifier == "bert":
            enc = self._cls_tok(texts, padding="max_length", truncation=True,
                                max_length=self._cls_ckpt["max_len"],
                                return_tensors="pt")
            return enc["input_ids"], enc["attention_mask"]

        import jieba

        vocab, max_len = self._cls_tok, self._cls_ckpt["max_len"]
        batch = []
        for t in texts:
            ids = [vocab.get(w, 1) for w in jieba.lcut(t)][:max_len]
            ids = ids + [0] * (max_len - len(ids))
            batch.append(ids)
        ids = torch.tensor(batch, dtype=torch.long)
        return ids, (ids != 0).long()

    @torch.no_grad()
    def analyze_many(self, texts, with_aspects=False):
        """批量分类；with_aspects 时逐条追加方面级结果。"""
        if not texts:
            return []
        ids, mask = self._encode_classifier(texts)
        logits = self._cls_model(ids.to(self.device), mask.to(self.device))
        probs = torch.softmax(logits, dim=1).cpu()

        results = []
        for i, text in enumerate(texts):
            label_id = int(probs[i].argmax().item())
            # 开题报告 4.2 要求输出"情感极性标签及概率分布"，此前只返回了
            # argmax 标签与单个置信度，这里补齐各类别概率
            dist = {
                COMPARE_CN.get(j, f"label_{j}"): round(float(probs[i][j].item()), 4)
                for j in range(probs.size(1))
            }
            results.append({
                "text": text,
                "label": COMPARE_CN.get(label_id, f"label_{label_id}"),
                "label_id": label_id,
                "confidence": round(float(probs[i].max().item()), 4),
                "probabilities": dist,
                "aspects": [],
            })

        if with_aspects and self.ensure_absa():
            for r in results:
                r["aspects"] = self._analyze_aspects(r["text"])
        return results

    def analyze(self, text, with_aspects=True):
        """单条分析，返回整体情感 + 方面级结果。"""
        res = self.analyze_many([text], with_aspects=False)[0]
        if with_aspects and self.ensure_absa():
            res["aspects"] = self._analyze_aspects(text)
        return res

    @torch.no_grad()
    def _analyze_aspects(self, text):
        """方面抽取 + 极性分类。

        解码逻辑与 predict_absa.predict_aspects 一致，这里复用已常驻的模型，
        避免每次调用都重新加载权重。
        """
        from predict_absa import POLARITY_CN

        enc = self._absa_tok(text, return_tensors="pt",
                             truncation=True, max_length=128)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        ex_logits, pol_logits = self._absa_model(ids, mask, return_spans=True)

        pred = ex_logits.argmax(dim=-1)[0].cpu().tolist()
        length = int(mask[0].sum().item())
        spans, cur = [], None
        for i in range(length):
            if pred[i] == 0:
                cur = i
            elif pred[i] == 2 and cur is not None:
                spans.append((cur, i))
                cur = None
        if cur is not None:
            spans.append((cur, length))

        aspects = []
        for idx, (s, e) in enumerate(spans):
            term = self._absa_tok.decode(ids[0][s:e], skip_special_tokens=True)
            pol_id = int(pol_logits[idx].argmax().item()) if pol_logits is not None else 2
            aspects.append({"term": term,
                            "polarity": POLARITY_CN.get(pol_id, "未知")})
        return aspects

    # ------------------------------------------------------------------

    def info(self):
        return {
            "classifier": self.classifier,
            "dataset": self.dataset,
            "device": self.device,
            "load_sec": self.load_sec,
            "absa_domain": self.absa_domain if self._absa_model else None,
            "absa_ready": self._absa_model is not None,
            "classifier_params_m": round(
                sum(p.numel() for p in self._cls_model.parameters()) / 1e6, 2),
            "absa_params_m": (round(
                sum(p.numel() for p in self._absa_model.parameters()) / 1e6, 2)
                if self._absa_model else None),
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="情感分析服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--model", default="bert",
                        choices=["textcnn", "bilstm", "bert"])
    parser.add_argument("--dataset", default="chnsenticorp",
                        choices=["chnsenticorp", "weibo"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-absa", action="store_true", help="只做整体情感")
    parser.add_argument("--eager-absa", action="store_true",
                        help="启动时即加载 ABSA 模型（默认首次使用时加载）")
    args = parser.parse_args()

    from app import create_app

    svc = SentimentService(classifier=args.model, dataset=args.dataset,
                           device=args.device, with_absa=not args.no_absa,
                           eager_absa=args.eager_absa)
    info = svc.info()
    print(f"模型已加载: {info['classifier']}/{info['dataset']} "
          f"| 设备 {info['device']} | 耗时 {info['load_sec']}s "
          f"| 参数 {info['classifier_params_m']}M")

    app = create_app(svc)
    print(f"服务启动: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
