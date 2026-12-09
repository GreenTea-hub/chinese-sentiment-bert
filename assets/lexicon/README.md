# 外部情感词典

## 文件

- `NTUSD_positive_simplified.txt`（2,811 行）
- `NTUSD_negative_simplified.txt`（8,277 行）

## 来源与许可

台湾大学 NTUSD 简体中文情感极性词典，经
`https://github.com/WfishingY/SentimentAnalysisDictionary` 获取，
原发布页为台大 NLP 实验室（http://nlg.csie.ntu.edu.tw/nlpresource/NTUSD-Fin/）。
该词典在学术研究中广泛使用，仅用于本课程项目的对照实验。

## 用法

默认不启用，保证既有实验结果不变。启用方式：

```bash
.venv\Scripts\python.exe scripts/run_baselines.py --extended --out baselines_extended.json
```

`src/models/lexicon.py:enable_external_lexicon()` 会载入这两个文件并切换到
jieba 分词。词表规模由内置的 积极 61 / 消极 49 扩充到 积极 2,676 / 消极 7,772。
