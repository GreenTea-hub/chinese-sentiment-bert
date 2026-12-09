# 分类侧实验分析

情感极性分类的完整实验记录：基线对比、BERT 消融、跨领域迁移与误差来源。
数据文件见 `results/summary.md`、`results/ablation_classifier.md`、
`results/transfer_douban.json`，图见 `results/figures/`。

## 一、口径

- ChnSentiCorp（中文酒店评论）7,766 条，8:1:1 划分，测试集 777 条；
- weibo_senti_100k 官方划分，训练 100k、测试 19,988 条；
- 指标为 Accuracy 与 Macro-F1（二分类下两者接近，但 Macro 对少数类更敏感）；
- 词典法只对命中情感词的样本给出判定，未命中判为 neutral 并**不计入指标**，
  故其数值是"判定子集"口径，与有监督方法不可直接横比（覆盖率 6.95% / 7.42%）。

## 二、主结果

| 方法 | ChnSentiCorp | weibo |
| --- | --- | --- |
| 情感词典规则法 | 0.611 / 0.587 | 0.593 / 0.536 |
| TF-IDF + SVM | 0.870 / 0.856 | 0.966 / 0.966 |
| TextCNN | 0.785 / 0.712 | **0.981 / 0.981** |
| BiLSTM | 0.794 / 0.741 | 0.978 / 0.978 |
| BERT 微调 | **0.888 / 0.873** | 0.976 / 0.976 |

（Acc / Macro-F1）

四点观察：

1. **ChnSentiCorp 上 BERT 领先明显**：比 BiLSTM 高 9.4 点 Acc。酒店评论句子较长、
   表达含蓄（"位置不错，可惜隔音差"），预训练带来的语义先验在这里起作用。
2. **weibo 上轻量模型反超**：TextCNN 0.981 高于 BERT 0.976。微博文本短、情感词
   直白，且训练量达 100k，轻量模型容量足够；BERT 在同等 epoch 下反而略欠拟合或
   受序列长度截断影响。
3. **SVM 是强基线**：weibo 上 0.966，仅比最好模型低 1.5 点。TF-IDF 对直白情感表达
   已经足够，这也解释了为什么该数据集上各方法差距都很小。
4. **词典法不可用**：覆盖率不足 8%，且判定口径不一致，只作对照，不参与结论。

## 三、BERT 消融

| 配置 | 可训练参数 | 测试 Acc | 测试 Macro-F1 |
| --- | --- | --- | --- |
| base 全量微调 | 102.27M | 0.8880 | 0.8732 |
| freeze6 冻结前 6 层 | 59.74M | 0.8880 | 0.8734 |
| lr1e-5 学习率降为 1e-5 | 102.27M | 0.8906 | 0.8720 |
| scratch 编码器随机初始化 | 102.27M | 0.8288 | 0.7840 |

（ChnSentiCorp，3 epoch，seed=42）

三条结论：

1. **预训练权重贡献 6.0 点 Acc / 8.9 点 F1**（0.888 vs 0.829；0.873 vs 0.784）。
   这是本项目对"为什么要用预训练模型"最直接的证据。
2. **冻结前 6 层不掉点，可训练参数减少 42%**（102.27M → 59.74M），Acc 与 F1 变化
   在 0.0002 以内。说明情感判别所需信息主要在上层，深层保留通用语义即可——
   对部署是直接收益（显存与训练成本下降）。
3. **学习率 2e-5 与 1e-5 基本等价**（Acc 差 0.26 点，F1 反向差 0.12 点），
   说明该任务对 lr 不敏感，调参空间有限。

## 四、跨领域迁移

用 ChnSentiCorp 训练的 BERT 直接评豆瓣短评（119 条星级弱标签，剔除 6 条中性后
113 条二分类）：

| 指标 | 值 |
| --- | --- |
| Accuracy | 0.7080 |
| Macro-F1 | 0.5568 |
| 负类召回 | 0.7000 |

相对域内 0.888 下降 18 点，Macro-F1 下降 31 点。豆瓣样本正类占 91%（103/113），
模型倾向判正，Macro-F1 更能反映这种偏置。域外泛化是本项目最明显的短板，
也说明仅靠单领域微调不足以支撑跨平台部署。

> 豆瓣为星级弱标签（3 星以下记负、4 星以上记正），标注噪声本身也是误差来源之一，
> 该结果只作泛化性参考，不作为模型优劣的判据。

## 五、图表

| 文件 | 内容 |
| --- | --- |
| `cm_{model}_{dataset}.png` | 5 张混淆矩阵（TextCNN/BiLSTM × chnsenticorp/weibo，BERT × chnsenticorp/weibo） |
| `curve_{model}_{dataset}.png` | 6 张训练曲线（train loss 与 val acc 逐 epoch） |

曲线直接读自权重内的 history，与训练过程一致，未重新推理。

## 六、复现

```bash
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1

# 评测矩阵（测试集指标 + 混淆矩阵）
.venv/Scripts/python.exe scripts/eval_matrix.py --datasets all --device cuda
# 训练曲线
.venv/Scripts/python.exe scripts/plot_curves.py
# 消融（base 复用已有权重，其余需训练）
.venv/Scripts/python.exe scripts/ablation_bert.py --dataset chnsenticorp --arm all --device cuda
# 跨领域迁移
.venv/Scripts/python.exe scripts/transfer_eval.py --device cuda --model bert
# 汇总
.venv/Scripts/python.exe scripts/aggregate_results.py
```

单卡实测：消融每组约 4 分钟（3 epoch / 388 步每 epoch），四组约 13 分钟；
测试集评测 weibo 侧（19,988 条）GPU 约 1 分钟。

## 七、中文预训练模型对比（开题 6.3 / 进展「后续实验」）

HF 官方站不可达，模型经 hf-mirror 直链下载到 `.hf_cache/manual/hfl/chinese-roberta-wwm-ext`
（393 MB，207 个张量），全程离线加载。相同超参（lr 2e-5 / batch 16 / 3 epoch /
max_len 128）在 ChnSentiCorp 上微调并评测：

| 模型 | Accuracy | Macro-F1 |
| --- | --- | --- |
| bert-base-chinese | 0.8880 | 0.8732 |
| chinese-roberta-wwm-ext | 0.8829 | 0.8681 |
| 差值 | −0.0051 | −0.0051 |

**结论：RoBERTa-wwm-ext 在该任务上并未超过 BERT**，两者差距很小（0.5 点）。
考虑到酒店评论任务本身简单、训练仅 3 轮，更大规模预训练的优势没有体现；
这一结果支持开题报告"选型结论"中选择 BERT 作为主模型的决定。

复现：
```bash
# 模型下载（hf-mirror 直链，绕开受限的 API）
for f in config.json vocab.txt tokenizer_config.json pytorch_model.bin; do
  curl -L -o .hf_cache/manual/hfl/chinese-roberta-wwm-ext/$f \
    https://hf-mirror.com/hfl/chinese-roberta-wwm-ext/resolve/main/$f
done
.venv/Scripts/python.exe scripts/compare_pretrained.py \
  --model-dir .hf_cache/manual/hfl/chinese-roberta-wwm-ext --device cuda
```


## 八、京东商品评论跨域评测

此前跨领域迁移只用 119 条豆瓣弱标签，结论不够稳。补充 DAMO_NLP/jd（Apache-2.0）
测试集 4,988 条（正类 48.94%），标注规范，源模型二分类可直接评测、无需剔除样本。

| 源领域 → 京东 | TextCNN | BiLSTM | BERT |
| --- | --- | --- | --- |
| ChnSentiCorp（酒店） | 0.6850 / 0.6766 | 0.6638 / 0.6422 | **0.8719 / 0.8718** |
| weibo（微博） | 0.5505 / 0.5497 | 0.5341 / 0.5332 | 0.6628 / 0.6354 |

（Acc / Macro-F1）

两点观察：

1. **领域相似度决定迁移效果**。酒店评论与电商评论同为长文本、产品/服务评价，
   BERT 从 0.888 只降到 0.872；微博为短文本口语，降到 0.663。
2. **轻量模型跨域崩塌更严重**。TextCNN 在域内 0.981，跨域到京东仅 0.685，
   说明它高度依赖源领域词表与表达习惯；BERT 的语义表示更稳健。

这修正了此前"豆瓣下降 18 点"的单一结论：跨域下降幅度取决于源领域与目标领域的
相似度，不能一概而论。

## 九、情感词典基线：扩展与一处符号错误修正

### 9.1 覆盖率低的真正原因不只是词表小

原实现用 `re.split` 按标点与空白切词，中文整句会成为一个 token，无法与词典匹配；
内置词表又只有积极 61 词、消极 49 词。两者叠加，判定覆盖率仅 6.95% / 7.42%。

### 9.2 修正一处符号错误

`predict()` 原写 `score = pos_score + neg_score`，而 `neg_score` 是累加的正数，
等于**消极词在推高正向得分**。内置词表只有 49 个消极词、命中概率低，这个错误
被小覆盖率掩盖；扩展到 7,772 个消极词后，Macro-F1 直接崩塌（0.587 → 0.463）。

修正为 `pos_score - neg_score` 后，内置词典的结果也发生变化，**此前报告中的
词典法数字（ChnSentiCorp 0.611 / 0.587、weibo 0.593 / 0.536）作废**，以本节为准。

### 9.3 引入 NTUSD 后的结果

| 词典 | ChnSentiCorp Acc / Macro-F1（覆盖率） | weibo Acc / Macro-F1（覆盖率） |
| --- | --- | --- |
| 内置词表（修正后） | 0.500 / 0.445（6.95%） | 0.689 / 0.669（7.42%） |
| NTUSD + jieba | **0.745 / 0.727（88.67%）** | **0.786 / 0.763（79.97%）** |

覆盖率从不足 8% 提升到 80–89%，判定子集上的准确率也显著提高。但与有监督方法
仍有明显差距（BERT 0.888 / 0.976），且 `neg` 词远多于 `pos` 词时会倾向判负，
说明规则法受词表分布影响较大——这也符合开题报告对其"依赖词典覆盖度、跨领域
泛化差"的判断。

> 口径：词典法只对判定出的样本计算指标，不同覆盖率下的数字不可直接与其他方法横比。

## 十、数据增强实验

进展报告「复杂表达识别…拟通过数据增强」。在 ChnSentiCorp 上做三种增强（随机删词 15%、
词序交换、少数类过采样）及其组合，同一 seed 训练后于原始测试集评测。完整表见
`results/data_augmentation.md`。

| 策略 | TextCNN Acc | BiLSTM Acc | BERT Acc |
| --- | ---: | ---: | ---: |
| 基线 | 0.785 | 0.794 | 0.888 |
| 随机删词 | 0.8069 | 0.7812 | — |
| 词序交换 | 0.7812 | 0.7323 | — |
| 少数类过采样 | 0.7735 | 0.7194 | — |
| 组合 | **0.8198** | 0.7902 | 0.8739 |

**结论**：增强只对轻量模型有效（TextCNN +3.5 点），且仅组合策略稳定；单一策略
在两模型上方向不一致。BERT 反而降 1.4 点——预训练表示本就鲁棒，人工噪声破坏了
句法完整性。过采样抬高 Macro-F1 但压低 Acc，实质是牺牲整体准确率换少数类召回。
因此**主模型不采用增强**；该实验作为负结果记录，回应进展报告要求。

## 十一、隐式情感探针集

开题 6.4「重点验证隐式方面的处理能力」。人工构造 50 条探针（正负各半），不含显性
情感词，靠事实陈述暗示态度。NTUSD 校验显示情感词命中仅 2.61%，确为隐式表达。

| 方法 | 准确率 | 正类 | 负类 |
| --- | ---: | ---: | ---: |
| TextCNN | 0.600 | 0.400 | 0.800 |
| BiLSTM | 0.620 | 0.960 | 0.280 |
| BERT | **0.840** | 0.840 | 0.840 |
| 词典法(NTUSD) | 0.857（仅判 14/50） | — | — |

**结论**：BERT 0.840 明显领先且两类均衡；轻量模型仅 0.60–0.62 且有系统性偏向
（TextCNN 偏判负、BiLSTM 偏判正），失去显式情感词线索后只能靠先验猜测。
词典法的高准确率是假象——覆盖率仅 28%。相比域内指标，BERT 降 4.8 点、轻量模型
降 18.5 点，**隐式表达是轻量模型的明确短板**。完整探针集与结果见 `results/implicit_probe.md`。
