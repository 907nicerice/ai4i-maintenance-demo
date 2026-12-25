# AI4I 工业设备预测性维护工作台

LangGraph 智能体、五个 ai4i-rf-v3 随机森林、SHAP 解释、BM25 知识库检索、确定性优先级计算，以及受工具证据约束的 DeepSeek 回答组织。

- 在线页面：<https://ai4i-maintenance-907.streamlit.app/>
- 云端部署仓库：<https://github.com/907nicerice/ai4i-maintenance-demo>

## 本地运行

Windows 下使用 Python 3.12。首次运行可在项目根目录执行：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m ensurepip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

双击 `启动.bat` 会以默认的 **v3 模式**启动（真实随机森林、示例知识库、离线规则规划），不需要 API Key。安装依赖后也可以：

```powershell
.venv\Scripts\python -m streamlit run app/main.py --server.address localhost
```

### 启用真实 DeepSeek

1. 首次配置密钥，运行：

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\configure_deepseek.ps1
   ```

   输入是隐藏的。脚本会先实际调用 `/models` 和一条最小 `/chat/completions` JSON 请求验证密钥、地址、模型与请求格式；验证通过后才用当前 Windows 用户的 DPAPI 加密保存到 `%LOCALAPPDATA%\AI4I\deepseek.dpapi`，不会写入项目目录或 Git。需要更换时运行 `-Reset`。

2. 运行 `启动DeepSeek.bat`（或 `.\deepseek.ps1`）。脚本会再次校验，然后以 `deepseek-demo` 模式启动；如果存在正式 `knowledge_base/cards.json`，自动切换为 `live` 模式。

脚本默认使用同济大学人工智能服务平台的 OpenAI 兼容网关，因为当前密钥是该平台发放的：

```text
DEEPSEEK_BASE_URL=https://agi.tongji.edu.cn/v1
DEEPSEEK_MODEL=DeepSeek-V4.1-Flash
```

**该平台按来源 IP 限制访问，需要连接校园网或学校 VPN。** 当前机器在 `TJ-WIFI` 下已验证可通过。使用学校网关时，`/user/balance` 不提供，诊断脚本会跳过（官方接口没有该路径时不会误报）。

如果改用 DeepSeek 官方付费 API（截至 2026-12-25 文档：模型 `deepseek-flash`、`deepseek-v4-pro`，地址 `https://api.deepseek.com`），可在运行前覆盖：

```powershell
$env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"
$env:DEEPSEEK_MODEL = "deepseek-flash"
```

官方 API 的 chat/completions 地址为 `https://api.deepseek.com/chat/completions`，项目会自动追加。JSON 模式使用 `response_format={"type":"json_object"}`。为降低成本与延迟，默认关闭思考模式：请求带 `thinking={"type":"disabled"}` 且 `reasoning_effort="none"`（后者在校园网关上必须，才能真正关闭隐藏推理）；可用 `DEEPSEEK_THINKING=enabled`、`DEEPSEEK_REASONING_EFFORT=low` 改回思考模式。校园网关会返回 `message.reasoning`，官方接口返回 `reasoning_content`，项目只读取最终 `content`。

参考：[DeepSeek 模型与价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing)、[Chat Completions](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion)、[JSON Output](https://api-docs.deepseek.com/zh-cn/guides/json_mode)、[Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)、[同济 AI 平台](https://agi.tongji.edu.cn/)。

## 四种运行模式

| `AI4I_MODE` | 预测模型 | 知识库 | 规划与回答 |
| --- | --- | --- | --- |
| `mock` | 模拟规则 | 示例卡 | 离线规则 |
| `v3` | ai4i-rf-v3 | 示例卡 | 离线规则 |
| `deepseek-demo` | ai4i-rf-v3 | 示例卡 | DeepSeek API |
| `live` | ai4i-rf-v3 | `knowledge_base/cards.json` | DeepSeek API |

当前 C 成员的正式知识库未交付，联调使用 `deepseek-demo`；放入 `knowledge_base/cards.json` 后 `deepseek.ps1` 会自动改用 `live`。正式评估只使用 `/live` 引用，防止把示例卡当作正式依据。

## DeepSeek 智能体与证据约束

- **规划**：模型读取自然语言，提取用户明确给出的字段、模式、是否复用历史，选择预测/检索/算分工具。模型不能补全缺失参数；`fields` 会与确定性提取结果核对，出现未提供数值即 `UNVERIFIED_FIELD`。
- **工具**：只允许三个注册函数。输入用 Pydantic 校验，工具结果再次校验；概率来自现有五个随机森林（`ai4i-rf-v3`），检查卡来自 BM25 知识库，优先级和得分来自确定性算分工具。执行器通过 `$steps.predict.*` 绑定预测结果，模型不负责填写预测概率。
- **回答组织**：模型生成 `summary`、`risk`、`checks_intro`、`checks_order`、`priority`。检查建议正文由程序从检索到的 KB 卡片原文填入，并附卡片编号、标题、出处和适用范围，模型不得改写或新增维修建议。`checks_order` 必须恰好覆盖所有检索卡。
- **校验**：若模型编造百分比、得分、优先级等级，遗漏总体概率/预警模式/低置信度模式，引用未检索卡片，或用多于两位小数输出得分，程序会做一次纠正重试；再次失败返回 `UNVERIFIED_ANSWER`，不展示不合格回答。
- **失败**：API 超时/传输错误/429/5xx 重试两次，仍失败返回明确的错误码（如 `LLM_UNAVAILABLE`、`HTTP_401`、`HTTP_403`、`HTTP_429`）；不会用离线结果冒充大模型结果。401 常见于密钥无效；403 可能是密钥无权限或当前网络不在平台允许网段；402 为官方余额不足。
- **安全与日志**：提示注入规则拦截、系统提示中将用户输入和工具证据标记为数据、工具白名单、参数校验、白名单卡来源、脱敏日志（`events.jsonl`）、原始响应日志（`responses.jsonl`）。运行目录 `runtime/` 被 Git 忽略。工具超时分别为预测 60s、检索 5s、算分 2s；接口请求默认 30s。

## 使用页面

保留原有表单、CSV 样本和仅自然语言三种输入方式。验收用自然语言：

```text
M 型设备，空气温度 298.9 K，工艺温度 309 K，转速 1300 rpm，扭矩 65 N·m，刀具已经使用 220 分钟。设备重要度是 5，预计停机 4 小时，维修费用约 12000 元。请判断故障风险，给出检查建议，并告诉我应该多快处理。
```

v3 基准：总体 67.67%，TWF 9.22%（低置信度），OSF 99.36%，P2，63.17 分。阈值、五个模型和 TWF 均保留，未修改。

其他可验证场景：缺少工艺温度时提示补参；负扭矩返回字段校验错误；转速 3000 超出训练范围时先要求确认并标注低置信度；同一会话追问“那应该检查什么？”只复用已有预测再做检索；明显提示注入在调用 API 前即 `INJECTION_BLOCKED`；API 失败时只显示错误码，不回退到离线回答。

离线解析仍使用中文关键词。输入表单时同名参数以表单为准。正式评估接口见 [接口说明](docs/interfaces.md)。

## 云端部署

云端入口是 `streamlit_app.py`，它保留访问码门禁、将 Streamlit Secrets 加载进进程环境后再运行 `app/main.py`。Streamlit Cloud 的入口文件必须设置为 `streamlit_app.py`。

需要配置的 Secrets（TOML）：

```toml
DEEPSEEK_API_KEY = "在你的 Streamlit Cloud Secrets 中填写"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
AI4I_MODE = "deepseek-demo"
AI4I_ACCESS_CODE = "一串足够长的随机访问码"
```

如果使用同济网关，把 `DEEPSEEK_BASE_URL` 改为 `https://agi.tongji.edu.cn/v1`、`DEEPSEEK_MODEL` 改为 `DeepSeek-V4.1-Flash`。示例文件见 [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example)；实际的 `.streamlit/secrets.toml` 永远不要提交。

**网络限制**：同济 API 按来源 IP 白名单限制校外访问。Streamlit Community Cloud 是校外主机，直接连接校园网关通常会被 403 拒绝。可行的生产方案是：使用官方 DeepSeek API；或在允许的校园网环境部署受保护的转发层，再让云端调用该转发层。不要把校内密钥提交到源码或 Git。

## 测试

```powershell
.venv\Scripts\python -m pytest -q
```

测试覆盖 mock/v3/页面、缺参、超范围确认、工具白名单、注入拦截、超时重试、401/403、证据校验失败、回答纠正重试、Secrets 桥接和真实 DeepSeek 协议结构。校验真实密钥是否可用：

```powershell
# 先在当前进程环境中设置 DEEPSEEK_API_KEY、DEEPSEEK_BASE_URL、DEEPSEEK_MODEL
.venv\Scripts\python -m src.agent.check_api
```

## 数据来源

`fixtures/ai4i2020.csv` 为用户提供的原始文件，10000 条。SHA256 为 `DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E`。AI4I 2020 Predictive Maintenance Dataset，UCI Machine Learning Repository，CC BY 4.0，DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)。

[系统架构与智能体设计](docs/architecture.md) · [接口与评估调用](docs/interfaces.md)
