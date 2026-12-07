# ABSA 实验台账

SemEval-2014 方面级情感分析（ABSA）的实验记录。训练按 run 分批执行，
每批结束后登记到 `runs.jsonl`，报告中的数据统一从这里取。

## 运行方式

```bash
# 单次 run（产物写入 outputs/absa/{domain}__{tag}/）
.venv/Scripts/python.exe src/train_absa.py --domain restaurant --tag base
# 登记到台账
.venv/Scripts/python.exe scripts/log_absa_run.py --run-id rest__base
```

`--tag` 会让每次实验落在独立目录，同一 domain 的多组实验不会互相覆盖权重。
`history.json` 里记录了每个 epoch 的损失、ATE-F1、Aspect-F1 与耗时。

## run 清单

### 主实验：5 折交叉验证 + 官方测试集评测

每折训练一次，产出两个结果：该折验证集上的极性指标（Aspect-F1）、以及该折权重
在官方测试集上的方面抽取指标（ATE-F1）。官方测试集不参与训练与选轮，无泄漏。

| run_id | 训练数据 | 评测集 | 用途 | 状态 |
| --- | --- | --- | --- | --- |
| `rest__fold{k}` | `restaurant_fold{k}_train` | `restaurant_fold{k}_test` | Aspect-F1（k=1..5） | 待跑 |
| `rest__fold{k}_official` | 复用上述权重 | `restaurant_officialtest` | 官方 ATE-F1 | 待跑 |
| `laptop__fold{k}` / `_official` | 同上 | 同上 | 同上 | 待跑 |

驱动脚本：`scripts/run_absa_eval.py --folds 5 --device cuda`

### 实测耗时（单卡 RTX 4070 Laptop 8GB）

| 项 | 实测值 |
| --- | --- |
| 单 epoch（restaurant，2432 条训练句） | 45.5 s |
| 单 epoch（laptop，2436 条） | 46.1 s |
| 单 run（3 epoch + 验证） | 约 2 min 20 s |
| 官方测试集评测（800 句，逐条解码） | 约 40 s |

全套 16 个 run（2 域 × 5 折训练 + 10 次官方评测 + 4 组消融）预计 35 分钟量级，
可一次跑完，无需分批。分批的意义在于出错重跑成本低，而非节省时间。

已完成：`rest__fold1`（ATE 0.6379 / Aspect 0.4714）、
`laptop__fold1`（0.3483 / 0.2488）；官方测试集 ATE-F1 分别 0.6777 / 0.3981。

### 消融实验

| run_id | tag | 内容 | 状态 |
| --- | --- | --- | --- |
| `rest__no_pol` | no_pol | 去掉极性监督，仅训练方面抽取 | 待跑 |
| `rest__freeze6` | freeze6 | 冻结 BERT 前 6 层 | 待跑 |
| `rest__lr1e-5` | lr1e-5 | 学习率降到 1e-5 | 待跑 |
| `laptop__no_pol` | no_pol | Laptop 复验一组消融 | 待跑 |

## 评测口径（重要）

| 指标 | 口径 | 依据 |
| --- | --- | --- |
| ATE-F1 | 官方 PhaseB 测试集（800 句，restaurant 1134 / laptop 654 个方面） | 官方发布了方面词与字符偏移 |
| Aspect-level F1 | 训练集 5 折交叉验证，均值 ± 标准差 | 官方未发布测试集极性金标注 |

官方带极性的 Gold 测试标注受 META-SHARE 学术非商业许可限制、禁止再分发，公开
数据包与镜像均不含该文件。故 Aspect-level F1 不能报在官方测试集上，两列口径
不同，不与文献数值直接横比。

## 台账字段

| 字段 | 含义 |
| --- | --- |
| `run_id` / `domain` / `tag` | run 标识，与 `outputs/absa/{run_id}/` 一致 |
| `epochs` / `lr` / `batch_size` | 该 run 的超参 |
| `train_size` / `test_size` | 参与训练的句子数 |
| `best_epoch` | 按 ATE-F1 取最优的轮次 |
| `ate_f1` / `aspect_f1` | 该轮次的方面抽取 F1 与 Aspect-level F1 |
| `total_sec` / `sec_per_epoch` | 总耗时与单轮耗时，用于排后续批次 |
| `ckpt` | 权重路径 |

同一 `run_id` 重复登记会覆盖旧行（重跑后以最新结果为准）。
