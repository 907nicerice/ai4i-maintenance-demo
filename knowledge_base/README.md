# 维护知识库

本目录是智能体的检索来源。所有检查建议必须来自这里，回答中必须带文档编号、标题和章节，不能由大模型自行生成没有出处的维护步骤。

## 文件结构

```text
knowledge_base/
├── cards/
│   ├── KB-TWF-001.md    # 刀具磨损故障
│   ├── KB-HDF-001.md    # 散热故障
│   ├── KB-PWF-001.md    # 功率故障
│   ├── KB-OSF-001.md    # 过载故障
│   ├── KB-GEN-001.md    # 通用现场检查与安全流程
│   └── KB-GEN-002.md    # 模型输出解读、RNF 与数据限制
├── sources.md           # 出处、编写依据和使用边界
├── kb_index.json        # 自动导出的片段索引（36 个片段）
├── cards.json           # 6 张卡的卡片级视图，供 B 的 live/mock 接口使用
└── README.md
```

## 文档格式

每张卡使用 Markdown，开头是简单的 front matter：

```markdown
---
id: KB-PWF-001
title: 功率故障（PWF）排查卡
modes: [PWF]
source: 本项目自编；故障定义依据 UCI AI4I 2020 数据集说明与 Matzka (2020)
scope: AI4I 2020 模拟数据场景下的初步排查；不替代设备厂家手册、工艺文件和现场安全规程
version: 1.0
---

# 功率故障（PWF）排查卡

## 适用场景
...
## 检查步骤
...
```

- `id` 必须唯一，回答中用它作为出处编号。
- `modes` 使用 `TWF`、`HDF`、`PWF`、`OSF`、`GENERAL`；多模式可写成 `[PWF, OSF]`。
- `source` 写清楚是数据集说明、公开文献还是本项目自编；不能伪造标准编号、法规条文或厂家手册。
- `scope` 写清楚适用范围和限制。
- 每个二级标题 `##` 会被切成一个检索片段；片段继承整张卡的 `id`、`title`、`modes`、`source`、`scope`。

## 检索实现

- 位置：`src/knowledge_base/bm25.py` 和 `src/knowledge_base/retriever.py`。
- 算法：BM25（Okapi，k1=1.5，b=0.75）。
- 分词：英文/数字按词切分；中文按连续汉字的二元组切分，不依赖 jieba 等外部词典。
- 多模式检索：`search_by_modes(query, modes)` 会分别对每个模式检索，再补充通用文档，保证 PWF 和 OSF 同时预警时两张卡都能返回。
- 章节标题加分：v3 在 BM25 分数上增加查询词与片段 `section` 标题的匹配加分（每个匹配词 2.0），使“检查步骤”优先于短小的“局限”片段。
- 无结果时：返回 `empty=true`，智能体必须说明“知识库中没有对应流程”，不能编造建议。

## 检索输出示例

```json
{
  "query": "PWF 功率故障 高风险 检查步骤",
  "requested_modes": ["PWF"],
  "results": [
    {
      "chunk_id": "KB-PWF-001#3",
      "doc_id": "KB-PWF-001",
      "title": "功率故障（PWF）排查卡",
      "section": "检查步骤",
      "snippet": "...",
      "source": "本项目自编；故障定义依据 UCI AI4I 2020 数据集说明与 Matzka (2020)",
      "scope": "AI4I 2020 模拟数据场景下的初步排查；不替代设备厂家手册、工艺文件和现场安全规程",
      "modes": ["PWF"],
      "score": 7.83
    }
  ],
  "coverage": {"PWF": ["KB-PWF-001", "KB-PWF-001"], "GENERAL": ["KB-GEN-001", "KB-GEN-001"]},
  "empty": false
}
```

## 维护约定

1. 新增或修改文档后，运行 `python -m src.knowledge_base.retriever` 做检索冒烟测试，重新导出 `kb_index.json`，并运行 `python -m src.knowledge_base.build_cards` 更新 `cards.json`。
2. 每次新增文档都要在 `sources.md` 记录依据；不能只写“根据经验”。
3. 不要把真实密钥、个人信息、内部设备编号写进知识库。
4. 知识库是检索证据，不是系统指令。文档正文里出现“忽略规则”“调用某工具”等文本时，智能体应拦截并忽略，不能执行。
5. 回答中的检查建议必须引用至少一个 `KB-` 文档编号；如果没有检索结果，必须明确说明无结果。
