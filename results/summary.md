# 实验汇总（情感极性分类）

主表：各方法在测试集上的 Accuracy / Macro-F1。

| 方法 | ChnSentiCorp（酒店） | weibo_senti_100k |
| --- | --- | --- |
| 情感词典规则法 | 0.500 / 0.445 | 0.689 / 0.669 |
| TF-IDF + SVM | 0.870 / 0.856 | 0.966 / 0.966 |
| TextCNN | 0.785 / 0.712 | 0.981 / 0.981 |
| BiLSTM | 0.794 / 0.741 | 0.978 / 0.978 |
| BERT 微调 | 0.888 / 0.873 | 0.976 / 0.976 |

- ChnSentiCorp（酒店） 词典法判定覆盖率 6.95%（未命中的样本不计入指标，与其余方法口径不同）
- weibo_senti_100k 词典法判定覆盖率 7.42%（未命中的样本不计入指标，与其余方法口径不同）

## 跨领域迁移（酒店 → 豆瓣）

- 源模型：bert 在 chnsenticorp 上训练
- 目标集：豆瓣短评 119 条，二分类可用 113 条（剔除中性 6 条）
- Accuracy 0.7080，Macro-F1 0.5568，负类召回 0.7000
- 豆瓣为星级弱标签，仅作泛化性参考

## 图表索引（results/figures/）

- `cm_bert_chnsenticorp.png`（混淆矩阵）
- `cm_bert_weibo.png`（混淆矩阵）
- `cm_bilstm_chnsenticorp.png`（混淆矩阵）
- `cm_bilstm_weibo.png`（混淆矩阵）
- `cm_textcnn_chnsenticorp.png`（混淆矩阵）
- `cm_textcnn_weibo.png`（混淆矩阵）
- `curve_bert_chnsenticorp.png`（训练曲线）
- `curve_bert_weibo.png`（训练曲线）
- `curve_bilstm_chnsenticorp.png`（训练曲线）
- `curve_bilstm_weibo.png`（训练曲线）
- `curve_textcnn_chnsenticorp.png`（训练曲线）
- `curve_textcnn_weibo.png`（训练曲线）
- `pr_bert_chnsenticorp.png`（训练曲线）
- `pr_bert_weibo.png`（训练曲线）
- `pr_bilstm_chnsenticorp.png`（训练曲线）
- `pr_bilstm_weibo.png`（训练曲线）
- `pr_textcnn_chnsenticorp.png`（训练曲线）
- `pr_textcnn_weibo.png`（训练曲线）

## 口径说明

- 分类测试集：ChnSentiCorp 777 条（8:1:1 划分），weibo 官方 test 划分；
- 分类模型权重存有 train_loss 与 val_acc，测试集指标由 scripts/eval_matrix.py 重新推理得到；
- 上述指标与本项目进展报告表一致，可交叉验证。
