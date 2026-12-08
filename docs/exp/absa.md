# 方面级情感分析（ABSA）实验分析

SemEval-2014 Task 4 的完整实验记录：评测口径、五折结果、消融、误差归因与推理效率。
数据见 `results/absa/`（`runs.jsonl` 台账、`eval_{domain}.json`、`error_analysis_*.md`）。

## 一、评测口径（先说清楚，否则数字会被误读）

SemEval-2014 官方是分阶段发布的：

| 文件 | 内容 | 含极性 |
| --- | --- | --- |
| `Restaurants/Laptop_Train_v2.xml` | 3041 / 3045 句，3693 / 2358 个方面 | ✅ |
| `*_Test_Data_PhaseA.xml` | 800 句，纯文本 | ❌ |
| `*_Test_Data_phaseB.xml` | 800 句，有方面词与字符偏移 | ❌ |
| `*_Test_Data_Gold.xml` | 800 句，含完整极性 | 仅在 META-SHARE，学术申请、禁止再分发 |

带极性的测试金标注在公开渠道（官方包、ModelScope、GitHub 镜像）均不存在。
因此本实验拆两个口径：

- **ATE-F1**：在官方 PhaseB 测试集（800 句）上评测，用官方给出的方面词位置作金标注；
- **Aspect-level F1**：在训练集上做 5 折交叉验证，报均值 ± 标准差。

两列口径不同，不与文献数值直接横比。取**最后一轮**而非最优轮聚合，避免在同一
验证集上选轮带来的乐观偏差。

## 二、五折主结果

| 领域 | Aspect-F1（5 折） | ATE-F1（5 折） | ATE-F1（官方测试集） |
| --- | --- | --- | --- |
| Restaurant | **0.4633 ± 0.0215** | 0.6115 ± 0.0184 | **0.6452 ± 0.0220** |
| Laptop | 0.2753 ± 0.0186 | 0.3730 ± 0.0231 | 0.3855 ± 0.0278 |

三点观察：

1. **Restaurant 全面优于 Laptop**（Aspect-F1 差 18.8 点）。Laptop 的方面词更短、
   更依赖上下文（"battery life"、"screen"），且标注分布更稀疏，抽取难度显著更高。
2. **交叉验证的标准差约 2 个点**，说明单次划分的结果不够可靠——此前用单次 8:2
   划分得到的 Laptop Aspect-F1 为 0.349，五折均值 0.275 才是更保守的估计。
3. 同一权重在官方测试集上的 ATE-F1 比折内高 2–3 点，因为官方测试集与训练集
   同源但句子构成不同，属正常波动范围。

## 三、消融实验

### 3.1 极性监督的影响（5 折，两种领域均验证）

| 领域 | 基线 ATE-F1（有极性监督） | 去掉极性监督 | 变化 |
| --- | --- | --- | --- |
| Restaurant | 0.6115 ± 0.0184 | **0.7153 ± 0.0277** | **+10.4** |
| Laptop | 0.3730 ± 0.0231 | **0.6381 ± 0.0289** | **+26.5** |

两个领域的均值区间完全不重叠，方向一致，且抽取损失同步下降（末轮 E-loss
0.0954 → 0.0304）。这不是随机波动。

### 3.2 其余三组（Restaurant 第 1 折对照，单折）

| 配置 | ATE-F1 | Aspect-F1 | 相对 fold1 基线 |
| --- | --- | --- | --- |
| 基线 fold1（联合训练） | 0.6379 | 0.4714 | — |
| 冻结编码器前 6 层 | 0.5841 | 0.4285 | −0.054 / −0.043 |
| 学习率降为 1e-5 | 0.5103 | 0.3746 | −0.128 / −0.097 |

> 这两组为单折结果，只用于观察方向，不作显著性结论。

四条结论：

1. **极性监督对方面抽取是干扰而非帮助**（本文最主要的发现）。去掉极性损失后
   ATE-F1 反而显著升高：Restaurant +10.4 点、Laptop **+26.5 点**，两域 5 折区间
   均不重叠。抽取损失从 0.0954 降到 0.0304，说明模型把容量集中到了定位上。
   Laptop 的效应远大于 Restaurant，因为该领域抽取任务本就吃紧、可分配的容量
   更少，再分担极性判断会明显拖累。**结论：联合训练的共享编码器存在任务冲突，
   而非互惠**，后续应改损失加权或"先抽后分类"的流水线方案。
2. **深层微调对 ABSA 有用**（冻结前 6 层掉 5.4 点 ATE）。这与分类侧的结论相反
   （分类侧冻结前 6 层不掉点），说明序列标注更依赖底层词形与边界信息。
3. **ABSA 对学习率更敏感**（1e-5 掉 12.8 点），同样与分类侧相反。
4. 去掉极性监督后 Aspect-F1 下降是预期内的：极性头未经训练，等于随机猜。

## 四、误差归因

Restaurant 第 1 折，608 句 / 757 个金标注方面：

| 类型 | 数量 | 占比 |
| --- | --- | --- |
| span 完全命中 | 613 | 81.0% |
| 漏检 | 53 | 7.0% |
| 边界偏移 | 91 | 12.0% |
| 过检 | **443** | — |
| 极性判反（命中 span 内） | 160 | — |

- 抽取召回已达 0.81，**主要误差是过检**：预测 1147 个方面 vs 金标注 757 个，
  精确率仅 0.53。模型倾向把相邻修饰语一并吞入，或把非方面词判为 B。
- 极性准确率 0.739（仅统计 span 命中的方面），判错集中在中性/冲突样本。
- 改进方向明确：抽取侧加解码约束（限制 span 长度、抑制重叠），比继续调极性头
  收益更大。

## 五、推理效率

单卡 RTX 4070 Laptop，batch=32：

| 项 | 值 |
| --- | --- |
| 参数量 | 109.49 M |
| 权重体积 | 438 MB |
| 单条延迟 P50 / P90 | 8.6 ms / 9.8 ms |
| 批量吞吐 | 2582 条/秒 |
| 加载耗时（冷 / 热） | 3.55 s / 0.75 s |

## 六、复现

```bash
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1

# 生成官方划分与 5 折
.venv/Scripts/python.exe scripts/prepare_semeval.py --folds 5
# 5 折训练 + 官方评测（支持断点续跑：--start-fold）
.venv/Scripts/python.exe scripts/run_absa_eval.py --folds 5 --device cuda
# 消融
.venv/Scripts/python.exe src/train_absa.py --domain restaurant --tag no_pol \
    --no-polarity --train-file data/processed/semeval2014_full/restaurant_fold1_train.jsonl \
    --test-file data/processed/semeval2014_full/restaurant_fold1_test.jsonl --device cuda
# 误差归因 / 推理基准 / 台账
.venv/Scripts/python.exe scripts/absa_error_analysis.py --domain restaurant \
    --ckpt outputs/absa/rest__fold1/ckpt.pt \
    --test-file data/processed/semeval2014_full/restaurant_fold1_test.jsonl --device cuda
.venv/Scripts/python.exe scripts/bench_inference.py --only absa --device cuda
.venv/Scripts/python.exe scripts/log_absa_run.py --all
# 消融汇总（5 折均值±标准差）
.venv/Scripts/python.exe scripts/summarize_absa_ablation.py
```

实测耗时：单 epoch 31–46 秒，单 run（3 epoch + 验证）约 2 分钟，官方测试集评测约 40 秒；
5 折 × 2 域（10 次训练 + 10 次评测）累计约 45 分钟。

## 七、局限

1. **极性无法在官方测试集上评测**（金标注受许可限制不可获取），只能用训练集交叉
   验证，与文献中的官方测试集数字不可直接比较。
2. **极性监督消融已做到 5 折**（两域各自 5 折，区间不重叠），但冻结深层与学习率
   两组仍为单折，只能看方向，不能作显著性判断。
3. 训练集 8:2 与 5 折的划分种子固定为 42，未做多次随机重复。
