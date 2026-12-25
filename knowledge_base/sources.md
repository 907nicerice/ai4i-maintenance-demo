# 知识库出处与编写依据

## 1. 数据与故障定义

- UCI Machine Learning Repository. *AI4I 2020 Predictive Maintenance Dataset*. Dataset ID 601.
  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. 2020 Third International Conference on Artificial Intelligence for Industries (AI4I), IEEE.

上述资料用于：

- `TWF`、`HDF`、`PWF`、`OSF`、`RNF` 的数据集定义和生成规则。
- 数据许可、字段含义、模拟数据性质和标签重叠说明。
- 模型限制、`RNF` 不可预测的说明。

## 2. 排查卡正文

四张模式排查卡和两张通用卡的检查步骤由本项目根据以下原则自编：

- 通用设备维护安全原则：能量隔离/挂牌上锁、个体防护、授权人员作业、不要绕过保护装置。
- 数据集给出的故障模式定义和本项目模型输出解读。
- 通用工程常识：先核对数据与传感器，再检查冷却、润滑、刀具、传动、电气和工艺负载，最后记录和升级。

排查卡正文**不是**任何厂家手册、行业标准、法规条文或认证程序的替代品。卡片中不引用具体标准编号或厂家型号，避免伪造出处。

## 3. 明确不作为依据的内容

- 不伪造 ISO、IEC、GB 等标准编号或条款。
- 不伪造厂家手册、维修工艺卡或安全认证结论。
- 不把 AI4I 的生成阈值（8.6 K、1380 rpm、3500/9000 W、11000/12000/13000 min·Nm）说成真实设备标准；这些数值只在解释数据集生成规则时出现。
- 不把模型概率、特征重要性或 SHAP 解释说成故障因果结论。

## 4. 知识库版本

- 版本：1.0
- 文档数：6
- 片段数：36
- 索引文件：`knowledge_base/kb_index.json`
- 检索方式：本地 BM25（Okapi），中文按连续汉字二元组切分，英文/数字按词切分。
- 每个片段保留 `doc_id`、标题、章节、原文、出处和适用范围，回答中的建议必须能追溯到文档编号。
