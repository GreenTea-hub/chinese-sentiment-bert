# -*- coding: utf-8 -*-
"""全局配置的自检：路径可用、超参与标签定义自洽。

配置错误会以"训练跑一半才崩"的形式暴露，代价很高，这里提前拦住。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import config  # noqa: E402


class TestPaths(unittest.TestCase):
    def test_base_dir_is_src(self):
        self.assertTrue(os.path.isdir(config.BASE_DIR))
        self.assertEqual(os.path.basename(config.BASE_DIR), "src")

    def test_project_dir_contains_repo_files(self):
        self.assertTrue(os.path.isdir(config.PROJECT_DIR))
        for name in ("README.md", "requirements.txt"):
            self.assertTrue(os.path.exists(os.path.join(config.PROJECT_DIR, name)),
                            f"项目根目录缺少 {name}")

    def test_output_dir_under_project(self):
        self.assertTrue(config.OUTPUT_DIR.startswith(config.PROJECT_DIR))

    def test_data_dir_under_project(self):
        self.assertTrue(config.DATA_DIR.startswith(config.PROJECT_DIR))


class TestHyperParams(unittest.TestCase):
    def test_seed_fixed(self):
        # 实验可复现的前提：seed 必须显式固定，不能依赖随机
        self.assertIsInstance(config.SEED, int)

    def test_positive_values(self):
        for name in ("TRAIN_BATCH_SIZE", "EVAL_BATCH_SIZE", "NUM_EPOCHS",
                     "MAX_SEQ_LEN"):
            self.assertGreater(getattr(config, name), 0, f"{name} 必须为正")

    def test_dropout_range(self):
        self.assertGreaterEqual(config.DROPOUT, 0.0)
        self.assertLess(config.DROPOUT, 1.0)

    def test_learning_rate_range(self):
        self.assertGreater(config.LEARNING_RATE, 0)
        self.assertLess(config.LEARNING_RATE, 1)

    def test_labels_defined(self):
        self.assertEqual(len(config.LABELS), 3)
        self.assertIn("积极", config.LABELS)
        self.assertIn("消极", config.LABELS)


if __name__ == "__main__":
    unittest.main()
