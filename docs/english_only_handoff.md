# 英文化改造交接文档（第 3 步）

写给接手这项工作的新会话。写于 2026-12-21，基于提交 `142747c`。文中列出的位置都查过代码；行号会变，所以只写文件名和函数名。

## 1. 目标与现状

**目标**：`master` 只生成面向美国读者的英文小说，清掉中文时代留下的文案、默认值、长度假设和向量模型。中文版保留在 `legacy/wow-postgresql-zh`，不要改动它。

**已完成**：提示词和生成内容全部为英文；谎言账本、自查、重复动作清单等质量功能已上线；`word_count` 已改为按英文单词计算（`orchestrator/app.py`，`len(prose.split())`）。

**基线**：`scripts/check_invariants.py` 0 违规，全套测试 1,296 个通过。

## 2. 要做的事

每一项单独提交，都要带回归测试。建议按下面的顺序做，前面的风险小，E 最大。

### A. 命令行、调度表和提示信息改成英文

| 文件 | 内容 |
|---|---|
| `src/ai_novel/cli.py` | 交互式选择、配置、删除确认等约 20 处 |
| `src/ai_novel/orchestrator/scheduler.py` | 状态表的表头、状态名（`待确认`、`连载中`、`已熔断`、`已完结`）和 `章`、`票` 等单位 |
| `src/ai_novel/memory/character_graph.py` | 建议角色退场的理由 |
| `src/ai_novel/memory/graph_validator.py` | 关系骤变、弧光停滞的说明 |
| `src/ai_novel/memory/pov_registry.py` | 视角规则的违规说明 |
| `src/ai_novel/memory/chapter_summary_deriver.py` | 用中文分号 `；` 连接剧情点，这段文字会进入后续章节的上下文 |
| `scripts/create_mock_interactions.py` | 演示数据，约 25 处 |

- 状态表按中文全角宽度对齐，改成英文后要重新核对列宽。
- 删除项目仍须输入 `DELETE` 确认，不能放宽。
- 有测试断言这些中文，先搜 `tests/` 再改。用中文数据检验 Unicode 处理的测试要保留。

### B. 数据库默认值

`migrations/versions/0001_initial_schema.py` 中，`projects.season` 默认 `第一季`，`update_schedule` 默认 `每周一更`；模型和仓库层已经是 `Season 1` 和 `New chapters weekly`。

- 新增迁移 `0003` 修改默认值，**不要改 0001**。
- 已有的行只更新仍等于旧默认值的，用户自己填的内容不动。
- 验证 `alembic upgrade head` 和回滚。回滚只恢复默认值，不必还原行内容，在迁移里写明。

### C. 按字符计算的长度

英文一个词平均约 6 个字符（含空格），同样的字符数装下的内容比中文少得多。

| 位置 | 现值 | 约合英文 |
|---|---|---|
| `l3_builder.py` `_CHUNK_MAX_CHARS` | 800 字符 | 130 词 |
| `l1_buffer.py` `closing_excerpt` | 2,500 字符 | 420 词 |
| `l1_compressor.py` `AGGREGATE_CHARS` | 6,000 字符 | 1,000 词 |
| `l1_compressor.py` `MIN_CHAPTER_CHARS` | 80 字符 | 13 词 |
| `chapter_summary_deriver.py` 的 `[:200]` | 200 字符 | 33 词，可能切在单词中间 |
| `orchestrator/app.py` 简介的 `[:200]` | 200 字符 | 同上 |

- 不要一律放大。它们决定每章送给模型多少上下文，影响质量和费用，要逐项说明取值理由。
- `_CHUNK_MAX_CHARS` 和 E 一起改，因为两者都需要重建向量，且要符合新模型的输入上限。
- `l3_builder.py` 按句号切句时没有处理 `Mr.`、`9.30` 这类情况，可一并检查。

### D. 章节里出现中文时的检查

提示词要求英文，但程序没有检查。发布前应发现正文、标题和摘要里混入的中日韩文字，并退回修改。

- 不要因为一次误报就让整本书暂停，参考 `4d810fe` 的教训。
- 带重音的拉丁字母（`café`、`naïve`）、弯引号、破折号都是正常内容。

### E. 换成英文向量模型

现在用的是 `BAAI/bge-small-zh-v1.5`（512 维）。候选是 `BAAI/bge-small-en-v1.5`（384 维）；动手前到模型页面核实维度、输入上限和查询前缀的用法，并锁定 revision。

涉及的位置：
- `memory/embedding.py`：模型名、revision、`_LOCAL_DIM`
- `db/pg_pool.py`：`DEFAULT_VECTOR_DIM`
- `l3_chunks.embedding vector(512)` 及其 HNSW 索引：需要新迁移
- `.env.example`、`README.md`、`docs/readme-zh.md`、`docs/architecture.md`、`AGENTS.md` 第 2 节第 5 条
- 写死 512 维的测试，搜 `512` 和 `bge`

注意：
- 512 维的向量不能转成 384 维，旧向量只能清掉，再从已发布章节重建。`L3Builder.rebuild_all` 可用，但目前**没有重建命令**，需要补一个。
- 在迁移之后、重建之前，读章节不能崩溃，应记录告警并降级。
- 换模型是为了检索更准，要用真实英文章节比较新旧模型找回的段落，不能只看测试通过。

### F. 文档与默认数据库

- `AGENTS.md`：写明 `master` 只做英文、面向美国读者。
- `.env.example`：`master` 和中文旧版的默认库名都是 `ai_novel`，容易误用同一个库。建议 `master` 改用新库名，例如 `ai_novel_en`。改示例即可，不要动用户的 `.env`。

## 3. 约束

- 先读 `AGENTS.md`，全部遵守。
- 不碰 `.env`、`.env.prod.local`、`workspace/`、`workspace_prod_test/`、`.audit/`。
- 测试只连接 `ai_novel_test`。开发库 `ai_novel` 的升级要先征得用户同意。
- 没有用户的明确许可，不推送，也不调用付费 API。
- 同一时间只让一个会话修改仓库。测试共用一个库，不能并行跑两套数据库测试；跑测试还会清空库里的样书。
- 改动会影响小说质量时，以质量为先，用样章验证后再采用。
- 全部完成后，请一个没有背景的审查者独立检查一遍。

## 4. 不在本次范围

提示词顺序与缓存、章节内断点续写、查询工具、英文项目 ID、输出上限默认值、小说质量功能的调整。
