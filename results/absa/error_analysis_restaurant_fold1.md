# ABSA 错误归因：restaurant

- 评测句数 608，gold 方面 757，预测方面 1147

| 类型 | 数量 | 占 gold 方面 | 说明 |
| --- | --- | --- | --- |
| 完全命中 | 613 | 0.8098 | span 与极性均需正确才计入极性 |
| 漏检 | 53 | 0.07 | 有 gold，预测无重叠 |
| 边界偏移 | 91 | 0.1202 | 有重叠但不完全相等 |
| 过检 | 443 | — | 预测方面无对应 gold |

- 极性判反 160，极性准确率 0.739

## 样例

- **spurious**：This is where the aforementioned line was.
  `{"type": "spurious", "text": "This is where the aforementioned line was.", "pred_span": [6, 7], "pred": "negative"}`
- **spurious**：I would highly recommend this place to everyone for any occasion!
  `{"type": "spurious", "text": "I would highly recommend this place to everyone for any occasion!", "pred_span": [6, 7], "pred": "positive"}`
- **miss**：It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food 
  `{"type": "miss", "text": "It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food and lot's of good looking people eating and hanging at the pink bar...", "gold_span": [36, 37], "gold": "neutral"}`
- **spurious**：It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food 
  `{"type": "spurious", "text": "It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food and lot's of good looking people eating and hanging at the pink bar...", "pred_span": [6, 7], "pred": "positive"}`
- **spurious**：It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food 
  `{"type": "spurious", "text": "It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food and lot's of good looking people eating and hanging at the pink bar...", "pred_span": [23, 24], "pred": "positive"}`
- **spurious**：It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food 
  `{"type": "spurious", "text": "It's the perfect restaurant for NY life style, it got cool design, awsome drinks and food and lot's of good looking people eating and hanging at the pink bar...", "pred_span": [30, 31], "pred": "positive"}`
- **polarity**：kalbi and nebbiolo do work together.
  `{"type": "polarity", "text": "kalbi and nebbiolo do work together.", "gold": "neutral", "pred": "positive"}`
- **polarity**：kalbi and nebbiolo do work together.
  `{"type": "polarity", "text": "kalbi and nebbiolo do work together.", "gold": "neutral", "pred": "positive"}`
- **spurious**：A one women show!
  `{"type": "spurious", "text": "A one women show!", "pred_span": [4, 5], "pred": "positive"}`
- **spurious**：Stumbled upon this gem of a pizza place and I will be going back frequently.
  `{"type": "spurious", "text": "Stumbled upon this gem of a pizza place and I will be going back frequently.", "pred_span": [7, 9], "pred": "positive"}`
- **boundary**：Once they ran out of Gnochi and made it for me from scratch!
  `{"type": "boundary", "text": "Once they ran out of Gnochi and made it for me from scratch!", "gold_span": [6, 9], "pred_span": [6, 7]}`
- **boundary**：After being told that our party of three would be seated in 10 minutes and watching other 
  `{"type": "boundary", "text": "After being told that our party of three would be seated in 10 minutes and watching other parties (multiples of 2 and higher) seated for 40 minutes, the three of us were squished into a small 2-person table.", "gold_span": [43, 47], "pred_span": [43, 44]}`
- **spurious**：After being told that our party of three would be seated in 10 minutes and watching other 
  `{"type": "spurious", "text": "After being told that our party of three would be seated in 10 minutes and watching other parties (multiples of 2 and higher) seated for 40 minutes, the three of us were squished into a small 2-person table.", "pred_span": [6, 7], "pred": "negative"}`
- **spurious**：After being told that our party of three would be seated in 10 minutes and watching other 
  `{"type": "spurious", "text": "After being told that our party of three would be seated in 10 minutes and watching other parties (multiples of 2 and higher) seated for 40 minutes, the three of us were squished into a small 2-person table.", "pred_span": [8, 9], "pred": "negative"}`
- **spurious**：After being told that our party of three would be seated in 10 minutes and watching other 
  `{"type": "spurious", "text": "After being told that our party of three would be seated in 10 minutes and watching other parties (multiples of 2 and higher) seated for 40 minutes, the three of us were squished into a small 2-person table.", "pred_span": [11, 12], "pred": "negative"}`
