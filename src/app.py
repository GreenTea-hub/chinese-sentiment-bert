# -*- coding: utf-8 -*-
"""Flask 演示界面：情感极性分类 + 方面级情感分析。

与旧版的区别：
- 模板拆到 templates/，样式拆到 static/，不再把整页 HTML 塞在字符串里；
- 模型由 serve.SentimentService 常驻，请求阶段只做前向计算；
- 支持批量输入（每行一条），失败时返回结构化错误而不是 500。

启动：
    .venv\\Scripts\\python.exe src/serve.py --port 5000
或（开发用，首次请求时才加载模型）：
    .venv\\Scripts\\python.exe src/app.py
"""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, render_template, request  # noqa: E402

_service = None
_service_lock = threading.Lock()


def _get_service():
    """首次使用时构建服务（避免 Flask 重载器重复加载权重）。"""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                from serve import SentimentService
                _service = SentimentService()
    return _service


def create_app(service=None):
    app = Flask(__name__, template_folder="templates", static_folder="static")

    if service is not None:
        global _service
        _service = service

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify(_get_service().info())

    @app.route("/analyze", methods=["POST"])
    def analyze():
        payload = request.get_json(force=True, silent=True) or {}
        text = (payload.get("text") or "").strip()
        if not text:
            return jsonify({"error": "empty text"}), 400

        t0 = time.perf_counter()
        result = _get_service().analyze(text)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(result)

    @app.route("/analyze_batch", methods=["POST"])
    def analyze_batch():
        payload = request.get_json(force=True, silent=True) or {}
        raw = payload.get("texts")
        if isinstance(raw, str):
            texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        elif isinstance(raw, list):
            texts = [str(x).strip() for x in raw if str(x).strip()]
        else:
            texts = []
        if not texts:
            return jsonify({"error": "empty texts"}), 400

        t0 = time.perf_counter()
        results = _get_service().analyze_many(texts)
        return jsonify({
            "n": len(results),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": results,
        })

    return app


if __name__ == "__main__":
    from serve import SentimentService

    svc = SentimentService()
    print(f"模型已加载: {svc.info()}")
    app = create_app(svc)
    print("启动演示界面: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
