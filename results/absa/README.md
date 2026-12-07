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

| run_id | domain | tag | 内容 | 状态 |
| --- | --- | --- | --- | --- |
| `rest__base` | restaurant | base | R1 主实验（训练集 8:2 划分） | 待跑 |
| `laptop__base` | laptop | base | R2 主实验 | 待跑 |
| `rest__no_pol` | restaurant | no_pol | R3 消融：不加入极性监督 | 待跑 |
| `rest__freeze6` | restaurant | freeze6 | R4 消融：冻结 BERT 前 6 层 | 待跑 |
| `rest__lr1e-5` | restaurant | lr1e-5 | R5 消融：学习率 1e-5 | 待跑 |
| `laptop__no_pol` | laptop | no_pol | R6 Laptop 复验一组消融 | 待跑 |

> 官方 Test_Data_phaseB.xml 缺少极性标注，当前主实验沿用训练集 8:2 划分；
> 完整标注版本接入后（`src/data/semeval.py`），R1/R2 会按官方 test 重新登记为新 run。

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
