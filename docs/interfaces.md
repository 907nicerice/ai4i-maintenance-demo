# B 端对接约定

以下为当前实现采用的接口草案，供三人冻结字段时核对。可执行定义见 `src/agent/tools.py`。

## A · 模型

已接入 A 的 `models/ai4i_maintenance_bundle.joblib` 和 `models/model_metadata.json`。启动时核对 SHA-256、版本和训练范围。`src/model/bridge.py` 调用原版 `ModelBundle.predict_record`，保留校准概率、预警阈值、置信度及解释方式。A 返回的局部 SHAP 覆盖总体和已预警模式，未预警项显示未提供。分模式风险等级沿用总体分级方式，分别使用各模式阈值和半阈值。优先级只读总体概率。原始训练与评估材料保存在 `taskA.zip`，本次没有改动模型、特征或阈值。

无需联网联调时使用 `Agent(use_v3=True)`，完整上线模式使用 `Agent(live=True)`，模拟模式使用 `Agent()`，DeepSeek 示例卡模式使用 `Agent(demo_llm=True)`。回归样本从 A 的 `evaluation/test_predictions.csv` 选取 UDI 12、77、3765、381、243，核对五个预测目标的 25 组概率及预警状态。

## C · 知识库

提供 UTF-8 的 `knowledge_base/cards.json`，结构参考 `fixtures/cards.json`。顶层为数组，每个对象必须包含唯一 id、title、mode、excerpt、source、scope。mode 为 TWF、HDF、PWF、OSF 或 GENERAL。excerpt 存可直接引用的原文段落，source 写可追溯的出处。每种模式可放多卡，B 按模式筛选并用 BM25 排序，每个模式取一条。通用卡用于未确定模式的请求。更新后重启服务加载索引。

## DeepSeek 回答与错误

`deepseek-demo` 和 `live` 模式只接受真实 API 成功返回并校验过的回答。模型规划和最终回答各一次 JSON 请求，必要时最终回答纠正重试一次。API 不可用或返回非法结构时返回错误码：

- `HTTP_401` / `HTTP_403`：密钥无效、无权限或当前网络不在平台允许网段；
- `HTTP_402`：官方账户余额不足；
- `HTTP_429`：限流；
- `LLM_UNAVAILABLE`：网络/传输失败且重试耗尽；
- `LLM_TRUNCATED` / `LLM_EMPTY` / `INVALID_JSON`：模型输出不能用；
- `UNVERIFIED_ANSWER`：回答未通过证据校验，不展示。

检查建议的正文必须直接来自本次检索的卡片，并在最终回答中显示卡片 id、标题、source、scope；C 交付正式 KB 后切到 `live` 再评估。

## C · 批量评估入口

在根目录的 Python 脚本中运行。session 使用每条任务独立的随机 ID，同一任务的追问沿用原 ID。正式评估前先配置 live 依赖及密钥。

```python
from uuid import uuid4
from src.agent.graph import Agent

agent = Agent(live=True)
session = uuid4().hex
result = agent.ask("检查 PWF", session)
print(result["rid"], result["steps"], result["results"], result["answer"], result["error"])
```

可选第三个参数 form 为六个设备字段及维护参数 `asset_criticality`、`downtime_hours`、`repair_cost`。独立算分时提供 `failure_probability`。收到 `CONFIRM_RANGE` 后用户明确确认才可在同一会话调用 `agent.ask("确认", session, confirmed=True)`。结果 events 内按 tool 等于三个注册函数名筛选实际调用，total 为后端总耗时毫秒。用户界面端到端耗时需另计提交到浏览器渲染完成的时间。使用 rid 关联 JSONL 的 request_id。正式评估另行保存每次输入和输出。

## 环境变量

`DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`、`AI4I_MODE`、`AI4I_ACCESS_CODE`；可选 `DEEPSEEK_THINKING`、`DEEPSEEK_REASONING_EFFORT`、`DEEPSEEK_TIMEOUT_SECONDS`、`DEEPSEEK_MAX_TOKENS`。`app/main.py` 与云端入口都先用 `src/config.py` 把 `st.secrets` 中的同名键桥接到进程环境，已有环境变量优先。Secrets 不打印、不写日志、不落盘。
