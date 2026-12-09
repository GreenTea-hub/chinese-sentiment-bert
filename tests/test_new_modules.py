# -*- coding: utf-8 -*-
"""本轮补做模块的测试：词典扩展、JD 数据转换、SemEval-2016 转换、隐式探针集。

这些模块分散在尚未合并的分支上（feat/exp-supplement、feq/data-extra、
feat/absa-2016），因此用条件跳过：模块/脚本存在时才测，不存在则 skip。
这样无论各分支以何种顺序合并进 main，测试套件都能正确运行——合并前跳过、
合并后自动生效，不会因缺文件而让 CI 红灯。
"""

import importlib.util
import json
import os
import sys
import unittest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

SCRIPTS = os.path.join(PROJECT_DIR, "scripts")
ASSETS = os.path.join(PROJECT_DIR, "assets")


def has_script(name):
    return os.path.exists(os.path.join(SCRIPTS, name))


def has_module(name):
    return importlib.util.find_spec(name) is not None


class TestLexiconExtension(unittest.TestCase):
    """词典扩展（feat/exp-supplement）：NTUSD 加载与符号修正。"""

    @classmethod
    def setUpClass(cls):
        from models import lexicon as L
        cls.L = L
        cls.has_ext = hasattr(L, "enable_external_lexicon")

    def test_predict_returns_tuple(self):
        # 符号修正后 predict 仍返回 (label, score) 二元组
        label, score = self.L.predict("这家店很好吃")
        self.assertIn(label, ("positive", "negative", "neutral"))
        self.assertIsInstance(score, (int, float))

    @unittest.skipUnless(has_script("run_baselines.py"), "基线脚本未合并")
    def test_external_lexicon_enabled(self):
        if not self.has_ext:
            self.skipTest("enable_external_lexicon 未合并")
        lexdir = os.path.join(ASSETS, "lexicon")
        if not os.path.isdir(lexdir):
            self.skipTest("assets/lexicon 未合并")
        self.L.enable_external_lexicon()
        self.assertGreater(len(self.L.POSITIVE_WORDS), 1000)
        self.assertGreater(len(self.L.NEGATIVE_WORDS), 1000)


class TestImplicitProbeAsset(unittest.TestCase):
    """隐式情感探针集（feat/exp-supplement）。"""

    @unittest.skipUnless(
        os.path.exists(os.path.join(ASSETS, "implicit_probe.jsonl")),
        "探针集未合并")
    def test_probe_format(self):
        path = os.path.join(ASSETS, "implicit_probe.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        self.assertGreaterEqual(len(rows), 40)
        for r in rows:
            self.assertIn("text", r)
            self.assertIn("label_id", r)
            self.assertIn(r["label_id"], (0, 1))

    @unittest.skipUnless(
        os.path.exists(os.path.join(ASSETS, "implicit_probe.jsonl")),
        "探针集未合并")
    def test_probe_balanced(self):
        path = os.path.join(ASSETS, "implicit_probe.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        pos = sum(r["label_id"] == 1 for r in rows)
        neg = sum(r["label_id"] == 0 for r in rows)
        self.assertGreater(pos, 0)
        self.assertGreater(neg, 0)


class TestSemeval2016Prepare(unittest.TestCase):
    """SemEval-2016 数据转换（feat/absa-2016）。"""

    @unittest.skipUnless(has_script("prepare_semeval2016.py"), "转换脚本未合并")
    def test_module_importable(self):
        spec = importlib.util.spec_from_file_location(
            "prepare_semeval2016", os.path.join(SCRIPTS, "prepare_semeval2016.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue(hasattr(mod, "convert"))


class TestJdPrepare(unittest.TestCase):
    """京东数据转换（feq/data-extra）。"""

    @unittest.skipUnless(has_script("prepare_jd.py"), "转换脚本未合并")
    def test_module_importable(self):
        spec = importlib.util.spec_from_file_location(
            "prepare_jd", os.path.join(SCRIPTS, "prepare_jd.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue(any(hasattr(mod, n) for n in ("main", "convert", "clean")))


if __name__ == "__main__":
    unittest.main()
