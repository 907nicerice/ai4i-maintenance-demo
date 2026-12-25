# 云端部署说明

本仓库的 Streamlit 入口是根目录的 `streamlit_app.py`，默认使用集成 v4 离线模式：

```text
A 的 v4 模型（overall / HDF / PWF / OSF）
+ B 的 LangGraph 智能体和三个工具
+ C 的 6 张维护卡、36 段知识库
+ 离线规则规划器（不调用外部大模型）
```

## 1. 本地确认

```powershell
cd AI4I_Predictive_Maintenance
pip install -r requirements.txt
streamlit run streamlit_app.py
```

默认 `AI4I_MODE=v4`。不配置任何密钥即可运行；TWF 显示“未部署”，RNF 不预测。

## 2. Streamlit Community Cloud

1. 把本仓库（至少包含 `streamlit_app.py`、`app/`、`src/`、`knowledge_base/`、`models/`、`configs/`、`fixtures/`、`requirements.txt`）推到 GitHub。
2. 在 Streamlit Cloud 新建 App：
   - Repository：你的仓库
   - Branch：部署分支
   - Main file path：`streamlit_app.py`
   - Python version：3.12 或 3.13（本项目在 3.13.9 验证）
3. 默认先保持离线 v4 模式，不需要任何 Secret。App 启动后应看到“随机森林 v4 · C 知识库 · 离线规划”。

## 3. 启用真实 DeepSeek

在 Streamlit Cloud 的 **App settings → Secrets** 中配置：

```toml
AI4I_MODE = "live"
DEEPSEEK_API_KEY = "sk-你的密钥"
AI4I_ACCESS_CODE = "独立的演示访问码"
# 可选，默认如下
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
```

或者在平台的 Environment Variables 中设置同名环境变量。代码通过 `os.getenv` 读取这些值。

注意：

- `AI4I_MODE` 只支持 `mock`、`v4`、`live`。
- `live` 模式需要有效 `DEEPSEEK_API_KEY`；没有密钥时请使用 `v4`。
- 当前仓库的评估结果 `36/36`、`12/12` 是 **v4 离线模式**，不是 `live` 模式结果。切换到 `live` 后应重新运行评估，不能直接沿用离线数字。
- 云端实例的文件系统是临时的，`runtime/` 下的 SQLite 会话库和 `logs/` 下的 JSONL 日志不会长期保存；如需持久化，应改用外部数据库或对象存储。

## 4. 建议的最小部署目录

```text
streamlit_app.py
requirements.txt
priority.json
.streamlit/config.toml
app/
src/
knowledge_base/
models/
configs/
fixtures/
logs/README.md
```

如果还需要复现训练和评估，请使用完整源码包，其中包含 `data/`、`evaluation/`、`tests/`、`docs/` 和 `evaluation/model_v3/`、`evaluation/model_v4/`。

## 5. 部署后自检

1. 首页能正常打开，没有 `ModuleNotFoundError`。
2. 默认案例能运行，结果为总体 67.67%、OSF 99.36%、TWF 未部署、P2 63.17。
3. 切换 CSV 样本、只预测、只检索、只优先级等场景能返回。
4. 如果启用 `live`，确认页面显示 DeepSeek 模式，且回答中的数字仍来自工具结果。
5. 不要在公开仓库提交 `DEEPSEEK_API_KEY`、`runtime/` 或运行日志。
