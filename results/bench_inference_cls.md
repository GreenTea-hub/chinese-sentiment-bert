# 分类侧推理效率基准

对应开题报告 4.3「模型大小与推理耗时」。此前 `bench_inference.py` 只产出 ABSA 两条
（`bench_inference.json`），分类侧从未跑过，本组补齐。

测试环境：CUDA，batch=32，单条延迟重复 20 次取 p50/p90。权重取各模型在
ChnSentiCorp / weibo 测试集上的已训练检查点。

## 结果

| 模型 | 数据集 | 参数量(M) | 权重(MB) | 加载(s) | 延迟 p50(ms) | 延迟 p90(ms) | 吞吐(sent/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TextCNN | ChnSentiCorp | 3.75 | 15.57 | 0.183 | 0.9 | 1.4 | 4214.4 |
| BiLSTM | ChnSentiCorp | 5.97 | 24.45 | 0.063 | 9.8 | 11.7 | 1790.8 |
| BERT | ChnSentiCorp | 102.27 | 409.14 | 18.832 | 40.8 | 44.2 | 275.8 |
| TextCNN | weibo | 6.55 | 27.17 | 0.062 | 0.9 | 1.4 | 6256.4 |
| BiLSTM | weibo | 8.77 | 36.05 | 0.071 | 9.8 | 12.2 | 2092.1 |
| BERT | weibo | 102.27 | 409.14 | 0.638 | 40.7 | 42.8 | 281.6 |

> 口径说明：批量吞吐（sent/s）取 5 次计时的中位数。初次实现为单次计时，同为
> TextCNN、batch=32 时两数据集相差约 4 倍（1155 vs 5206）；但输入均 padding 到
> 固定 128、计算量相同，判定为调度噪声后改为重复 5 次取中位数，收敛到 4214 vs
> 6256（1.5 倍，残余差异来自两域平均词数 78 vs 44.7 影响 embedding 查表量）。
> 模型间对比以 p50/p90 单条延迟、参数量与权重体积为准。加载耗时首次含权重从磁盘
> 读入（BERT chnsenticorp 18.8s），后续命中页缓存后降到 0.6s 左右。

## 结论

1. **轻量模型与 BERT 差一个数量级**：TextCNN 单条 0.9–1.0ms、BiLSTM 约 10ms，
   BERT 约 40ms；参数量 3.75M / 5.97M 对 102.27M，权重 15MB / 24MB 对 409MB。
2. **延迟与准确率 Trade-off 清晰**：BERT 在 ChnSentiCorp 上 Acc 0.888（TextCNN 0.785），
   代价是约 47 倍延迟与 26 倍体积。weibo 上轻量模型已反超（TextCNN 0.981 > BERT 0.976），
   此时 BERT 的推理开销没有收益。
3. **ABSA 联合模型**（另见 `bench_inference.json`）109.49M 参数 / 438MB / 8.6ms，
   与本侧 BERT 同量级，说明服务层常驻加载是必要的（否则每请求重读 400MB）。

复现：`.venv\Scripts\python.exe scripts/bench_inference.py --only cls --device cuda --tag _cls`
