# 系统封装与部署说明

情感分析系统的服务层、接口与部署方式。对应开题报告"系统整体"与进展报告
"系统完善"两条。

## 一、分层结构

```
src/serve.py       服务层：模型常驻 + 统一推理接口（SentimentService）
src/app.py         Flask 路由与请求校验
src/templates/     页面模板
src/static/        样式
scripts/batch_predict.py   离线批量预测
```

调用链：`serve.py` 启动 → `SentimentService` 加载权重 → `app.create_app(service)`
挂载路由。模型只在服务初始化时加载一次，请求阶段只做前向计算。

## 二、改造动机（实测数据）

原实现把整页 HTML 写在字符串里，且 `src/app.py` 在每个请求里调用
`predict.predict()`，而 `predict()` 内部每次都执行 `load_model()`，
等于每个 HTTP 请求重新读一次权重并重建模型对象。

实测（CPU，chnsenticorp / bert）：

| 方式 | 单次请求耗时 |
| --- | --- |
| 每次请求重载（冷启动后首个请求） | 7.42 s |
| 每次请求重载（权重已在页缓存，仍需重建模型） | 0.69 s |
| 模型常驻（本次改造后） | 0.13 – 0.15 s |

冷启动差距约 50 倍，热态差距约 5 倍。批量 32 条一次前向，摊薄后约 75 ms/条。

另有一处顺带修正：原 `predict.predict()` 里 `idx_to_label` 算出来却未使用，
标签实际由硬编码的 `cn_map = {0: 消极, 1: 积极, 2: 中性}` 决定。当前两个数据集
均为二分类且 0=负面 / 1=正面，硬编码与之一致，故未改动推理逻辑，只在服务层
保留同样的映射以免行为漂移。

## 三、接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 演示页面 |
| GET | `/health` | 模型状态：分类器、数据集、设备、加载耗时、参数量、ABSA 是否就绪 |
| POST | `/analyze` | `{"text": "..."}` → 整体情感 + 完整概率分布 + 方面级结果 + 单次耗时 |
| POST | `/analyze_batch` | `{"texts": ["...", ...]}` 或换行分隔的字符串 → 逐条结果 + 总耗时 |

概率分布形如 `{"消极": 0.0334, "积极": 0.9666}`（各类之和为 1），对应开题报告
4.2 的输出要求。前端在置信度低于 0.6 时显示"结果仅供参考，建议人工复核"的提示，
落实进展报告"系统完善"一条。

单条返回示例：

```json
{
  "text": "这家酒店位置很好，早餐也很丰富，但隔音太差。",
  "label": "积极",
  "label_id": 1,
  "confidence": 0.8216,
  "aspects": [],
  "latency_ms": 844.9
}
```

空文本返回 `{"error": "empty text"}` 与 HTTP 400，不再抛 500。

## 四、启动

```bash
# 服务方式（推荐，模型启动时加载）
.venv/Scripts/python.exe src/serve.py --port 5000 --model bert --dataset chnsenticorp
# 只做整体情感，不加载 ABSA（省 438MB 内存）
.venv/Scripts/python.exe src/serve.py --no-absa
# 开发方式（首次请求时才加载）
.venv/Scripts/python.exe src/app.py
```

参数：`--host` `--port` `--model {textcnn,bilstm,bert}` `--dataset {chnsenticorp,weibo}`
`--device {cpu,cuda}` `--no-absa` `--eager-absa`。

## 五、离线运行

本机 `transformers` 无法联网取模型，必须指定本地缓存：

```bash
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1
```

未设置时会报 `OSError: Can't load the configuration of 'bert-base-chinese'`。

## 六、批量预测

```bash
.venv/Scripts/python.exe scripts/batch_predict.py --input reviews.txt \
    --format csv --output outputs/batch.csv --aspects --device cuda
```

输出 jsonl（默认）或 csv；`--aspects` 追加方面级结果。实测 5 条中文：加载 7.2s、
推理 1.2s，分布 积极 2 / 消极 3。

## 七、已知限制

1. **ABSA 仅对英文有效**：方面级模型基于 `bert-base-uncased` 与 SemEval-2014
   英文语料训练，中文输入基本抽不出方面词（实测返回空列表）。中文演示只看整体
   情感极性，方面级能力用于英文样例（如 `The food is great but the service was horrible`）。
   若要中文方面级，需换中文预训练底座并在中文 ABSA 语料上重训，属后续工作。
2. **分类模型为二分类**：中性无对应类别，输入偏中性时会被压到积极/消极一侧，
   置信度偏低可作为提示信号（界面已展示置信度）。
3. **未做鉴权与并发压测**：仅本地演示用途，`host` 默认 `127.0.0.1`。
