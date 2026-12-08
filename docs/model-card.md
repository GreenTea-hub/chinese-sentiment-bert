# 模型卡（Model Card）

本项目训练与交付的四个模型，以及它们的结构、指标、推理性能与使用限制。
权重文件均不入库（`.gitignore` 中的 `outputs/`），由训练脚本重新生成。

## 一、模型总览

| 模型 | 任务 | 参数量 | 权重体积 | 训练脚本 |
| --- | --- | --- | --- | --- |
| TextCNN | 情感极性分类（二分类） | 6.55 M | 26 MB | `src/train.py --model textcnn` |
| BiLSTM | 情感极性分类（二分类） | 8.77 M | 35 MB | `src/train.py --model bilstm` |
| BERT 微调 | 情感极性分类（二分类） | 102.27 M | 409 MB | `src/train.py --model bert` |
| ABSA 联合模型 | 方面抽取 + 方面极性 | 109.49 M | 438 MB | `src/train_absa.py` |

参数量按 `vocab_size=50000`（分类侧）与 `bert-base-uncased`（ABSA）计。TextCNN 与
BiLSTM 的体积主要来自词表 embedding，换数据集时词表规模会变。

## 二、结构说明

**TextCNN**：Embedding → 三组一维卷积（核宽 2/3/4，各 128 通道）→ 全局最大池化 →
Dropout → 全连接。适合捕捉局部情感短语（"不值这个价"）。

**BiLSTM**：Embedding → 2 层双向 LSTM（隐藏 256）→ 末状态拼接 → Dropout → 全连接。
支持按 mask 计算真实长度，整条 padding 时 clamp 到 1 以免除零。

**BERT 微调**：`bert-base-chinese` 取 `[CLS]` 表示 → Dropout → 全连接。支持冻结前 N 层
（`scripts/ablation_bert.py`）与随机初始化对照。

**ABSA 联合模型**：共享 BERT 编码 → 双头：BIO 序列标注（方面抽取）+ 方面极性四分类
（positive/negative/neutral/conflict）。抽取损失对 B/I 类加权 10 倍以缓解类别不平衡。
训练时可关闭极性监督（`--no-polarity`）或冻结编码器前 N 层（`--freeze-layers`）。

## 三、性能

### 3.1 情感极性分类（测试集 Acc / Macro-F1）

| 模型 | ChnSentiCorp（777 条） | weibo（19,988 条） |
| --- | --- | --- |
| TextCNN | 0.785 / 0.712 | 0.981 / 0.981 |
| BiLSTM | 0.794 / 0.741 | 0.978 / 0.978 |
| BERT 微调 | **0.888 / 0.873** | 0.976 / 0.976 |

酒店评论上 BERT 领先 9.4 点，微博上轻量模型反超——后者文本短、情感直白，
预训练收益被数据量（10 万条）抵消。详见 `docs/exp/classifier.md`。

### 3.2 方面级情感分析

| 领域 | Aspect-F1（5 折） | ATE-F1（官方 800 句） |
| --- | --- | --- |
| Restaurant | 0.4633 ± 0.0215 | 0.6452 ± 0.0220 |
| Laptop | 0.2753 ± 0.0186 | 0.3855 ± 0.0278 |

官方测试集无极性金标注（见数据卡 4.2），故 Aspect-F1 为训练集交叉验证口径，
与文献中的官方测试集数字不可直接比较。详见 `docs/exp/absa.md`。

## 四、推理性能

单卡 RTX 4070 Laptop（8 GB），ABSA 联合模型 batch=32：

| 项 | 值 |
| --- | --- |
| 单条延迟 P50 / P90 | 8.6 ms / 9.8 ms |
| 批量吞吐 | 2,582 条/秒 |
| 加载耗时（冷 / 热） | 3.55 s / 0.75 s |

分类侧在 CPU 上实测 BERT 单条约 415 ms、TextCNN/BiLSTM 约 10–20 ms，仅作量级参考。
服务层通过模型常驻把每请求耗时从 0.69 s 降到 0.13–0.15 s（见 `docs/exp/system.md`）。

## 五、使用

```bash
# 单条预测
.venv/Scripts/python.exe src/predict.py --model bert --dataset chnsenticorp "这家酒店很舒适"
# 方面级（英文）
.venv/Scripts/python.exe src/predict_absa.py --text "The food is great but the service was horrible."
# 服务
.venv/Scripts/python.exe src/serve.py --port 5000
```

## 六、已知限制

1. **ABSA 仅对英文有效**：方面级模型基于 `bert-base-uncased` 与 SemEval-2014 英文语料，
   中文输入基本抽不出方面词。中文场景只能看整体情感极性。
2. **分类模型为二分类**：没有中性类，偏中性的输入会被压到积极/消极一侧。界面展示
   置信度，低置信度可作为"结果不可靠"的提示。
3. **weibo 指标略偏乐观**：测试集有 1.68% 与训练集重复（见数据卡 4.1）。
4. **跨领域下降明显**：酒店评论训练的 BERT 直接评豆瓣短评，Acc 从 0.888 降到 0.708、
   Macro-F1 降到 0.557。单领域微调不足以支撑跨平台部署。
5. **ABSA 的抽取精确率偏低**：预测 1,147 个方面 vs 金标注 757 个，精确率 0.53，
   过检是主要误差来源；改进方向是抽取侧解码约束而非继续调极性头。

## 七、训练配置

| 项 | 值 |
| --- | --- |
| 随机种子 | 42（固定，保证可复现） |
| 分类：batch / lr / epoch | 16 / 2e-5 / 3 |
| ABSA：batch / lr / epoch | 16 / 2e-5 / 3 |
| 最大序列长度 | 128 |
| Dropout | 0.1（BERT 侧）/ 0.5（TextCNN、BiLSTM） |
