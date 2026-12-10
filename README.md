# chinese-sentiment-bert

《人工智能导论》课程设计作业 —— 基于预训练语言模型的中文文本情感分析系统。
由**曾理（组长）、谢嘉辉、王文挺、邱润峰**四人共同完成。

## 项目简介

选题为课程项目指南**题目7：自然语言处理（情感分析方向）**：

1. **情感极性分类（核心）**：判断中文评论的情感极性并输出置信度与概率分布；
2. **方面级情感分析（扩展）**：抽取评论中的方面词，并判断每个方面的情感极性。

以 BERT 系列预训练模型微调为主线，以情感词典规则法、TF-IDF+SVM、TextCNN、BiLSTM 为基线，
覆盖"数据—模型—实验—分析—系统封装"完整流程。分类数据集为二分类（积极/消极）；
中性类仅在豆瓣补充数据中出现，因源模型二分类而在评测时剔除。

## 项目进度

| 周次 | 阶段 | 状态 |
| --- | --- | --- |
| 第 1–3 周 | 项目分组 | ✅ 已完成 |
| 第 4–6 周 | 前期准备（文献阅读、数据收集） | ✅ 已完成 |
| 第 7 周 | 开题报告 | ✅ 见 `docs/开题报告-情感分析系统.md` |
| 第 8–11 周 | 技术方案设计与基线实现 | ✅ 已完成，见 `docs/项目进展报告.md` |
| 第 12 周 | 进度检查 | ✅ 已完成 |
| 第 13–15 周 | 实验分析与系统封装 | ✅ 已完成（对比/消融/可视化/服务封装） |
| 第 16 周 | 项目汇报 | 🔄 报告与 PPT 准备中 |

## 小组分工

| 成员 | 分工 | 主要产出 |
| --- | --- | --- |
| 曾理（组长） | 项目管理、总体架构、数据收集与预处理、仓库维护、报告统稿 | 数据模块、数据集卡、测试与 CI、最终报告 |
| 谢嘉辉 | 情感极性分类模块：基线模型与 BERT 微调 | 5 方法评测矩阵、BERT 消融、预训练模型对比、跨领域迁移 |
| 王文挺 | 方面级情感分析模块 | ABSA 联合模型、5 折评测、传统基线、消融与误差归因 |
| 邱润峰 | 实验评测与可视化、系统封装与演示界面、汇报 PPT | Flask 服务层、Web 界面、PR 曲线、推理基准、PPT |

## 仓库结构

```
├── README.md
├── docs/
│   ├── 开题报告-情感分析系统.md/.docx
│   ├── 项目进展报告.md/.docx/.pdf
│   ├── 最终报告.md             # 实验汇总与结论
│   ├── dataset-card.md         # 数据卡：来源、规模、口径、已知问题
│   ├── model-card.md           # 模型卡：结构、指标、效率、限制
│   └── exp/
│       ├── classifier.md       # 分类实验分析
│       ├── absa.md             # ABSA 实验分析
│       └── system.md           # 系统封装与部署说明
├── src/
│   ├── config.py
│   ├── data/                   # preprocess / dataset / semeval
│   ├── models/                 # textcnn / bilstm / bert_sentiment / absa_joint
│   │                           # / td_lstm / ata_lstm / lexicon
│   ├── utils/metrics.py
│   ├── train.py                # 分类训练（支持 --pretrained / --out-name）
│   ├── train_absa.py           # ABSA 联合训练（支持 --tag / --no-polarity）
│   ├── train_absa_baseline.py  # ABSA 传统基线训练
│   ├── evaluate.py             # 分类评测
│   ├── predict.py  predict_absa.py
│   ├── serve.py                # 模型常驻服务层
│   ├── app.py                  # Flask 路由
│   ├── templates/  static/     # 页面模板与样式
│   └── service/                # （预留）
├── scripts/
│   ├── setup_env.ps1           # 一键环境配置
│   ├── prepare_data.py  download_data.py   # 数据下载与整理（SHA256）
│   ├── prepare_jd.py           # 京东商品评论清洗（ModelScope DAMO_NLP/jd）
│   ├── crawl_douban.py  convert_douban.py  # 豆瓣补充数据
│   ├── check_data.py           # 数据一致性与跨划分泄漏检查
│   ├── run_baselines.py        # 词典法（内置/NTUSD）+ SVM
│   ├── eval_matrix.py          # 分类评测矩阵与混淆矩阵
│   ├── plot_curves.py  plot_pr_curve.py    # 训练曲线 / PR 曲线
│   ├── aggregate_results.py    # 汇总结果表
│   ├── ablation_bert.py        # BERT 消融
│   ├── hparam_grid.py          # 超参网格（lr × batch × epoch）
│   ├── compare_pretrained.py   # 三预训练模型对比
│   ├── transfer_eval.py  transfer_eval_jd.py  # 豆瓣 / 京东跨领域迁移
│   ├── data_augmentation.py    # 数据增强（删词/换序/过采样）
│   ├── implicit_probe_eval.py  # 隐式情感探针集评测
│   ├── bench_inference.py      # 分类 + ABSA 推理效率基准
│   ├── prepare_semeval.py      # SemEval-2014 官方划分与 5 折
│   ├── prepare_semeval2016.py  # SemEval-2016（Rest15+16）转换
│   ├── run_absa_eval.py        # ABSA 双口径评测驱动
│   ├── absa_error_analysis.py  # 误差归因
│   ├── absa_polarity_accuracy.py  # 方面情感分类准确率
│   ├── compare_joint_pipeline.py  # 联合训练 vs 流水线
│   ├── aspect_info_ablation.py    # 有无方面信息消融
│   ├── implicit_aspect_analysis.py  # 隐式方面分析
│   ├── summarize_absa_ablation.py
│   ├── log_absa_run.py
│   ├── batch_predict.py        # 离线批量预测
│   └── make_docx.py  make_progress_report.py  md2docx.py  # 文档转换
├── tests/                      # 75 项 unittest
├── .github/workflows/ci.yml    # push/PR 自动测试
├── results/                    # 指标、图表、实验台账
├── requirements.txt
├── data/                       # 原始数据与权重（本地，不入库）
└── outputs/                    # 权重与中间产物（本地，不入库）
```

## 快速开始

```powershell
# 1. 环境（自动创建 .venv、按 GPU 装 PyTorch、安装依赖）
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1

# 2. 数据（ModelScope 下载 + SHA256 校验 + 清洗划分）
.venv\Scripts\python.exe scripts\prepare_data.py
.venv\Scripts\python.exe scripts\check_data.py     # 体检：完整性 / 泄漏

# 3. 训练与评测
.venv\Scripts\python.exe src\train.py --model bert --dataset chnsenticorp
.venv\Scripts\python.exe src\evaluate.py --model bert --dataset chnsenticorp
.venv\Scripts\python.exe scripts\eval_matrix.py --datasets all --device cuda

# 4. ABSA（5 折 + 官方测试集评测）
.venv\Scripts\python.exe scripts\prepare_semeval.py --folds 5
.venv\Scripts\python.exe scripts\run_absa_eval.py --folds 5 --device cuda

# 5. Web 演示（推荐入口，模型启动时加载一次）
$env:HF_HOME = "$PWD\.hf_cache"; $env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe src\serve.py --port 5000

# 6. 测试
.venv\Scripts\python.exe -m unittest discover -s tests
```

**进阶实验**（复现报告中的补充结果，脚本均可 `--help` 查看参数）：

```powershell
# 分类侧
.venv\Scripts\python.exe scripts\hparam_grid.py --device cuda
.venv\Scripts\python.exe scripts\compare_pretrained.py --reuse --device cuda
.venv\Scripts\python.exe scripts\transfer_eval_jd.py --device cuda
.venv\Scripts\python.exe scripts\run_baselines.py --extended --out baselines_extended.json
.venv\Scripts\python.exe scripts\data_augmentation.py --strategy all --model textcnn --device cuda
.venv\Scripts\python.exe scripts\implicit_probe_eval.py --device cuda
.venv\Scripts\python.exe scripts\bench_inference.py --only cls --device cuda --tag _cls

# ABSA 侧
.venv\Scripts\python.exe scripts\prepare_semeval2016.py
.venv\Scripts\python.exe scripts\aspect_info_ablation.py --device cuda
.venv\Scripts\python.exe scripts\implicit_aspect_analysis.py --device cuda
.venv\Scripts\python.exe scripts\absa_polarity_accuracy.py --device cuda
```

**离线运行注意**：本机无法访问 HuggingFace 官方站，必须先设置
`HF_HOME=<项目>/.hf_cache` 与 `HF_HUB_OFFLINE=1`，否则加载模型会报
`OSError: Can't load the configuration`。驱动脚本已自动注入。
`chinese-bert-wwm-ext` / `chinese-roberta-wwm-ext` 需从 hf-mirror 直链下载
到 `.hf_cache/manual/hfl/`（约 393MB × 2），下载方式见 `docs/exp/classifier.md`。

## 数据集

| 数据集 | 规模 | 用途 |
| --- | --- | --- |
| ChnSentiCorp_htl_all | 7,766 条（8:1:1） | 情感极性分类（测试 777 条） |
| weibo_senti_100k | 100k 训练 + 19,988 测试 | 情感极性分类 |
| SemEval-2014 Task 4 | Restaurant 3041+800 / Laptop 3045+800 | 方面级情感分析 |
| SemEval-2016 Task 5（Rest15+16） | 2098 训练 / 1081 测试 | ABSA 跨年份评测 |
| 京东商品评论（DAMO_NLP/jd） | 45,009 训练 / 4,988 测试 | 电商领域迁移验证 |
| 豆瓣电影短评 | 119 条（星级弱标签） | 跨领域泛化验证 |
| 隐式情感探针集 | 人工构造 50 条（正负各半） | 隐式表达专项评测 |

`data/raw/` 与 `data/processed/` 不入库，由 `scripts/prepare_data.py`、
`scripts/prepare_jd.py`、`scripts/prepare_semeval2016.py` 分别生成。
已知数据问题（weibo 测试集 1.68% 与训练集重复、SemEval-2014 官方测试集缺极性
标注）见 `docs/dataset-card.md`。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| `docs/开题报告-情感分析系统.md` | 选题背景、方案、分工 |
| `docs/项目进展报告.md` | 中期进展与初步结果 |
| `docs/最终报告.md` | 完整实验汇总、结论与展望 |
| `docs/exp/classifier.md` | 分类：主结果、消融、超参网格、三模型对比、京东/豆瓣迁移、数据增强、隐式探针、词典法 |
| `docs/exp/absa.md` | ABSA：双口径评测、五折、极性/方面信息消融、传统基线、联合vs流水线、隐式方面、SemEval-2016、误差归因 |
| `docs/exp/system.md` | 系统：分层、接口、性能、已知限制 |
| `docs/dataset-card.md` / `docs/model-card.md` | 数据与模型卡 |

## 运行环境

Python 3.12 / PyTorch 2.6.0+cu124 / Transformers / scikit-learn / jieba / Flask / matplotlib；
单卡 RTX 4070 Laptop（8 GB），CUDA 可用。依赖见 `requirements.txt`。

## 结果与局限

分类与 ABSA 的完整指标见 `results/summary.md`、`results/absa/eval_*.json` 与
`docs/exp/` 下三份分析。模型大小、推理耗时与已知限制见 `docs/model-card.md`。
