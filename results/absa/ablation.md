# ABSA 消融汇总

口径：每个 run 取最后一轮指标，与主矩阵一致。

| 配置 | 折数 | ATE-F1 | Aspect-F1 |
| --- | --- | --- | --- |
| restaurant 基线（5 折） | 5 | 0.6115 ± 0.0184 | 0.4633 ± 0.0215 |
| restaurant 无极性监督（5 折） | 5 | 0.7153 ± 0.0277 | 0.3682 ± 0.0580 |
| restaurant 冻结前 6 层 | 1 | 0.5841 | 0.4285 |
| restaurant lr=1e-5 | 1 | 0.5103 | 0.3746 |
| laptop 基线（5 折） | 5 | 0.3730 ± 0.0231 | 0.2753 ± 0.0186 |
| laptop 无极性监督（5 折） | 5 | 0.6381 ± 0.0289 | 0.2429 ± 0.0145 |

## 分组明细

- **restaurant 基线（5 折）**：`rest__fold1`、`rest__fold2`、`rest__fold3`、`rest__fold4`、`rest__fold5`
- **restaurant 无极性监督（5 折）**：`rest__no_pol`、`rest__no_pol_fold2`、`rest__no_pol_fold3`、`rest__no_pol_fold4`、`rest__no_pol_fold5`
- **restaurant 冻结前 6 层**：`rest__freeze6`
- **restaurant lr=1e-5**：`rest__lr1e-5`
- **laptop 基线（5 折）**：`laptop__fold1`、`laptop__fold2`、`laptop__fold3`、`laptop__fold4`、`laptop__fold5`
- **laptop 无极性监督（5 折）**：`laptop__no_pol`、`laptop__no_pol_fold2`、`laptop__no_pol_fold3`、`laptop__no_pol_fold4`、`laptop__no_pol_fold5`
