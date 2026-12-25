# AI4I 工业设备预测性维护智能体

路线一：经典机器学习 + 大模型/智能体。项目把 A 的随机森林模型、B 的 LangGraph 智能体和 C 的维护知识库、测试与评估整合成一个可运行的本地系统。

**当前版本：`ai4i-rf-v4`**。v4 在 v3 基础上移除了 TWF 头：v3 的 TWF 在测试集上只有 10 个正样本，89 个预测正例中 82 个误报，精确率 0.0787，因此 v4 只部署 `overall`、`HDF`、`PWF`、`OSF` 四个模型。TWF 仍包含在总体标签 `Machine failure = max(TWF,HDF,PWF,OSF,RNF)` 中，但系统不再输出 TWF 概率，只明确说明“TWF 未部署”；`RNF` 不建模，系统不输出其概率。

模型包 `models/ai4i_maintenance_bundle.joblib` 的 SHA-256 为 `5c64ba5dd32d14457700626b7bb5e75fcd795e0e3f3500314fadb1d5d7b3a69a`。

## 快速开始

```powershell
cd AI4I_Predictive_Maintenance
pip install -r requirements.txt
streamlit run streamlit_app.py
```

也可以运行根目录的 `启动.bat`。默认 `AI4I_MODE=v4`：使用 v4 模型、C 的知识库和离线规则规划器。`AI4I_MODE=mock` 使用示例预测；`AI4I_MODE=live` 需要配置有效的 `DEEPSEEK_API_KEY`。

## 当前结果

| 项目 | 结果 |
|---|---:|
| 功能测试 | 12 条任务 × 3 次 = 36/36 通过 |
| 工具选择正确率 | 100% |
| 提示注入测试 | 4 条任务 × 3 次 = 12/12 通过 |
| 端到端延迟均值 | 153.13 ms |
| 总体模型测试集 PR-AUC | 0.9372 |
| 总体模型测试集 ROC-AUC | 0.9933 |
| 总体模型精确率 / 召回率 | 0.9254 / 0.8857 |
| HDF / PWF / OSF PR-AUC | 0.9963 / 1.0000 / 1.0000 |

以上是 **离线 v4 模式** 的结果：A 的 v4 模型、B 的 LangGraph 智能体和 C 的 36 段知识库真实加载，但未调用 DeepSeek，`formal_llm_evaluation=false`。36/36 和 12/12 不能当作真实大模型的效果；配置 `DEEPSEEK_API_KEY` 并切换 `AI4I_MODE=live` 后应重跑同一套任务。

v4 的模型测试指标与 v3 的 `overall`、`HDF`、`PWF`、`OSF` 完全一致；v3 的 TWF 指标作为移除依据保存在 `evaluation/model_v3/`。v3 模型包归档在 `archive/model_v3_final/`。

## 目录结构

```text
app/                 Streamlit 页面入口
src/agent/           B 的 LangGraph 智能体、工具、规划器、日志
src/model/           A 的训练、模型包、桥接与校验
src/data/            数据加载、标签修正与划分
src/knowledge_base/  C 的 BM25 与维护知识库检索
knowledge_base/      6 张维护卡、36 个片段及来源
models/              当前 v4 模型包、元数据、模型评估
evaluation/          任务、运行脚本、原始结果、指标、图表
  model_v4/          v4 测试集指标与预测
  model_v3/          v3 指标与预测（TWF 移除依据）
  results/           智能体指标、失败分析、幻觉抽检
docs/                报告、数据卡、评估设计、局限、演示脚本
demo/                演示幻灯片、旁白、视频
tests/               单元测试与集成测试
archive/             A/B 原始交付和 C 早期参考实现
```

## 复现

```powershell
# 1. 重新训练 v4（可选；仓库已带模型包）
python -m src.model.train --config configs/models.json --output-dir models --evaluation-dir evaluation/model_v4

# 2. 导出模型评估兼容视图
python evaluation/export_model_eval.py

# 3. 生成或核对任务（可选）
python evaluation/build_tasks.py

# 4. 智能体功能与注入评估
python evaluation/run_agent_eval.py --repeats 3
python evaluation/run_injection_eval.py --repeats 3
python evaluation/compute_metrics.py
python evaluation/make_figures.py
python evaluation/analyze_model_failures.py
python evaluation/prepare_hallucination_audit.py

# 5. 测试
pytest -q

# 6. 报告（DOCX；PDF 可由 LibreOffice 转换）
python docs/build_report.py
```

演示材料：

```powershell
python demo/make_slides.py
powershell -ExecutionPolicy Bypass -File demo/make_audio.ps1
powershell -ExecutionPolicy Bypass -File demo/make_video_720p.ps1
powershell -ExecutionPolicy Bypass -File demo/make_video.ps1
```

## 关键文档

- [整合报告](docs/report.md)
- [云端部署说明](DEPLOY.md)
- [数据卡](docs/data_card.md)
- [评估设计](docs/evaluation_design.md)
- [局限与风险](docs/limitations.md)
- [贡献声明](docs/contribution.md)
- [演示脚本](docs/demo_script.md)

## 重要边界

- AI4I 2020 是模拟数据，故障标签由规则生成；模型和阈值不能直接迁移到真实设备。
- `RNF` 是随机故障，不建模；测试集没有 `RNF` 正样本，不能评估其召回率。
- `TWF` 在 v4 中未部署；总体预警仍可能由 TWF 引起，但系统不能单独归因。
- 知识库排查步骤由项目根据公开资料和通用安全原则自编，不构成厂家手册、安全认证或维修放行依据。
- 当前公开的 B 版 Streamlit 页面仍可能使用示例知识库；本仓库的本地版已接入 C 的知识库和 v4 模型，重新部署后在线页面才会同步。
