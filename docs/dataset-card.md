# 数据卡（Dataset Card）

本项目使用的四个数据集，以及它们的来源、规模、标签口径与已知问题。
所有数据文件均不入库（`.gitignore` 中的 `data/`），复现时由脚本自动下载整理。

## 一、总览

| 数据集 | 任务 | 规模（训练/验证/测试） | 平均长度 | 许可 |
| --- | --- | --- | --- | --- |
| ChnSentiCorp_htl_all | 情感极性分类（酒店评论） | 6,212 / 776 / 777 | 128 字 | Apache-2.0 |
| weibo_senti_100k | 情感极性分类（微博） | 80,000 / 10,000 / 19,988 | 66 字 | Apache-2.0 |
| SemEval-2014 Task 4 | 方面级情感分析 | 3,041+800 / 3,045+800（Restaurant/Laptop） | 73 / 78 字 | 学术非商业，禁止再分发 |
| 豆瓣电影短评（自行爬取） | 跨领域泛化验证 | 119 条（弱标签） | 58 字 | 仅课程研究用途 |

## 二、标签口径

内部统一使用英文标签 + 数值 id，避免中文标签在 CSV/JSON 里反复转码：

| 标签 | id | 说明 |
| --- | --- | --- |
| negative | 0 | 消极 |
| positive | 1 | 积极 |
| neutral | 2 | 中性（仅豆瓣少量样本，分类模型为二分类，评测时剔除） |

`src/data/preprocess.py:normalize_label()` 是唯一入口，支持 `0/1/2`、`positive/negative/neutral`、
`1.0/2.0` 三类写法，异常输入抛 `ValueError` 而不是静默丢弃。

## 三、类别分布

| 数据集 | negative | positive | neutral |
| --- | --- | --- | --- |
| ChnSentiCorp（训练） | 1,952（31.4%） | 4,260（68.6%） | — |
| 京东商品评论（训练） | 22,588（50.2%） | 22,421（49.8%） | — |
| weibo（训练） | 40,061（50.1%） | 39,939（49.9%） | — |
| 豆瓣 | 10（8.4%） | 103（86.6%） | 6（5.0%） |

ChnSentiCorp 正类占近七成，因此报告同时给 Accuracy 与 Macro-F1——只看 Accuracy
会掩盖负类表现。豆瓣正类占 91%，跨领域评测必须看 Macro-F1 与负类召回。

## 四、已知问题（重要）

### 4.1 weibo 存在跨划分重复

`scripts/check_data.py` 实测：

| 数据集 | 去重训练集 | 去重测试集 | train∩test | train∩val | val∩test |
| --- | --- | --- | --- | --- | --- |
| ChnSentiCorp | 6,212 | 777 | 0 | 0 | 0 |
| weibo | 79,312 | 19,939 | **335** | 178 | 38 |

weibo 测试集中有 335 条（1.68%）文本与训练集完全相同，另有 688 条训练集内部重复。
**这会使 weibo 的测试指标略微偏高**，估算影响在 0.5 个百分点以内（重复样本大多
本就被正确分类），但报告引用 weibo 数字时应注明该口径。

ChnSentiCorp 无任何跨划分重复，其指标不受影响。

### 4.2 SemEval-2014 测试集缺极性标注

官方只发布到 PhaseB：800 句含方面词与字符偏移，但**不含极性**。带极性的 Gold
标注受 META-SHARE 学术非商业许可限制、禁止再分发，公开渠道（官方包、ModelScope、
GitHub 镜像）均不存在该文件。

因此方面抽取（ATE-F1）可在官方测试集上评，方面极性只能在训练集上做 5 折交叉验证。
详见 `docs/exp/absa.md`。

### 4.3 豆瓣为弱标签

星级映射规则（3 星以下记负、4 星以上记正）本身带噪声，且样本量仅 119 条、
正类占 91%。该数据只用于观察跨领域泛化趋势，不作为模型优劣的判据。

### 4.4 情感词典覆盖率的历史口径问题

词典法基线原实现按标点切词，中文整句成为单个 token，无法与词表匹配，判定覆盖率
仅 6.95%（ChnSentiCorp）/ 7.42%（weibo）。此外 `predict()` 曾写成
`score = pos_score + neg_score`，而 neg_score 为正数累加，等于消极词在推高正向
得分——内置词表仅 49 个消极词时被低覆盖率掩盖。**此前报告中的词典法数字
（0.611/0.587、0.593/0.536）作废**，以 `docs/exp/classifier.md` 第九节为准。

引入 NTUSD 简体词典并改用 jieba 分词后，覆盖率升至 88.67% / 79.97%，判定子集
Acc/Macro-F1 为 0.745/0.727、0.786/0.763。词表文件见 `assets/lexicon/`，来源为
台湾大学 NLP 实验室，经 `WfishingY/SentimentAnalysisDictionary` 获取，仅用于对照实验。

补充数据集来源：京东商品评论见 ModelScope `DAMO_NLP/jd`（Apache-2.0）；
SemEval-2016 Task 5 经 `NEUDM/absa-quad` 的 Rest15+Rest16 子集获取，
转换脚本 `scripts/prepare_semeval2016.py`。

## 五、获取与校验

```bash
# 下载 + 清洗 + 划分（含 SHA256 校验，保证团队成员数据一致）
.venv/Scripts/python.exe scripts/prepare_data.py

# 体检：文件齐备性、格式合法性、类别分布、跨划分泄漏
.venv/Scripts/python.exe scripts/check_data.py
```

`check_data.py --strict` 在缺少必需文件时返回非零退出码，可直接用于 CI 或提交前自查。

## 六、引用

- ChnSentiCorp：谭松波中文情感挖掘酒店评论语料库
- weibo_senti_100k：中文微博情感二分类数据集
- SemEval-2014 Task 4：Pontiki M, et al. SemEval-2014 Task 4: Aspect Based Sentiment Analysis


## 七、京东商品评论（补充数据集）

来源 `https://modelscope.cn/datasets/DAMO_NLP/jd`，Apache-2.0，字段 `sentence,label,dataset`，
label 0=负面 / 1=正面。原始 CSV 中 357 行（train）与 44 行（dev）格式损坏，已丢弃。

`scripts/prepare_jd.py` 统一清洗为 JSONL，产出 `data/processed/jd/{train,test}.jsonl`，
并把 SHA256、条数、标签分布写入 `results/jd_manifest.json`。

用途：作为第三个跨领域评测目标（电商评论），与豆瓣一起衡量模型的领域泛化能力。
