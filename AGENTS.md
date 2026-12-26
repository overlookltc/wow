# AGENTS.md — `ai-novel-deepagents` (`wow`)

本文件为所有在本仓库工作的 AI 编码代理与协作者提供统一的架构铁律、开发纪律与提交门禁。详细架构请查阅索引文档，勿在本文件重复拷贝。

## 1. 仓库状态与当前主线

- **当前主线（`master`）**：**PostgreSQL 16 + `pgvector`** 存储迁移（Stage P1–P5）已全部完成，应用层无状态，章节提交为单事务 ACID。后续新功能在 `master` 上开发。
- **产品方向**：`master` 只生成面向美国读者的英文小说。提示词、生成内容、命令行文案和默认值一律用英文，长度限制按英文单词考虑；中文小说只在 `legacy/wow-postgresql-zh` 维护。`docs/` 与本文件供开发者阅读，继续使用中文。
- **质量优先**：小说质量先于成本。会影响小说质量的改动，要用真实样章验证后再采用。
- **旧版归档**（只修缺陷，不加新功能）：
  - `legacy/wow-postgresql-zh`：PostgreSQL 稳定版，归档起点 `6c5553a`（849 passed）。尚未打标签，待用真实 LLM 跑通一章后再打。
  - `legacy/sqlite-zh` 与不可变标签 `v1.0-sqlite`：SQLite + FAISS 稳定版（Stage 8, 815 passed）。
  - 运行旧版必须使用独立的工作目录与数据库，不得与 `master` 共用：`master` 后续的表结构迁移可能使旧版报错。`master` 的默认库名是 `ai_novel_en`，旧版是 `ai_novel`。
  - **禁止**在 `master` 中复制旧目录或继续引入新的本地文件存储旁路。
- **核心参考文档**：
  - `docs/architecture.md`：Agent 编排、L1/L2/L3 记忆分层与质量门控架构。
  - `docs/api.md`：读者侧 HTTP API 契约。
  - 当前表结构以 `migrations/versions/` 为准。PG 迁移方案（Stage P1–P5 的设计依据与验收标准）已完成使命，原文保留在 `legacy/wow-postgresql-zh` 的 `docs/pg_migration_plan.md`。

## 2. 不可违背的架构铁律

1. **禁止绕过统一存储抽象**：
   - 数据库连接必须走统一入口（`PGPool`），禁止在业务代码里直接调用 `psycopg.connect()`，禁止重新引入 `sqlite3`。
   - L2 全局状态（含 `Tension_Architecture`、`Psycho_Matrix` 等）必须通过 `L2Store` 读写，禁止在 `memory/` 包外裸写 `l2_documents`。
   - 项目元数据必须走统一加载/仓库层（`ProjectRepository`），禁止业务代码直接调用 `ProjectManifest.model_validate_json()`。
2. **时间与时区**：
   - 禁止在持久层和调度逻辑中使用裸 `datetime.now()`；所有时间戳必须显式使用 UTC（`datetime.now(timezone.utc)`），PG 表统一使用 `TIMESTAMPTZ`。
3. **不可信输入边界（LLM 输出、外部配置与索引）**：
   - 解析 LLM JSON 必须拒绝 `NaN` / `Infinity` / `-Infinity`；质量门控（`factory/quality_gate.py`）必须用 `math.isfinite` 拦截非数值与 `bool`，不得静默放行。
   - 写入 Markdown / frontmatter 的标题必须过滤 `[\r\n]+` 防注入；解析关系/状态字符串需兼容半角与全角分隔符（模型输出不可信，不认全角写法会悄悄丢掉关系变化），并校验非空。
   - 正文、章名、摘要和读者抉择在提交前必须经过语言检查（`factory/language_check.py`），不得把中日韩文字发布给读者或传给后续章节；正文里剧情需要的少量招牌、人名除外。
   - 配置数值（如超时、冷却时间）必须校验有限性与上下界；非核心缓存/索引损坏时须记录告警并安全降级，不得直接崩溃读路径。
4. **鉴权顺序与并发安全**：
   - 需要用户身份的 API 路由必须**先执行 `require_user()` 鉴权**，再解析项目或查询业务数据，防止未认证探测。
   - 只读 `SELECT` 禁止包裹写事务（`PGPool.transaction()`）；跨项目批处理/日常维护必须做**单项目异常隔离**。
   - 章节提交（`final_commit`）收口到单一 PG 事务；调度抢占使用 `FOR UPDATE SKIP LOCKED` 与 `pg_try_advisory_lock`，禁止重新引入本地 `FileLock`。
5. **嵌入维度一致性**：
   - 默认本地嵌入模型为 `BAAI/bge-small-en-v1.5`（384 维，L2 归一化，`pgvector` 使用内积 `<#>` 与 `vector_ip_ops`）。修改模型维度前必须同步处理表结构迁移与向量重建（`ai-novel reindex`）。
6. **谎言真相隔离**：
   - 尚未拆穿的谎言，其真相与动机不得作为输入交给写正文的环节（N6、N7、自查），也不得交给 N3、N9 和建书时的人物设定，因为它们的产出会传到写手手里；N8 的提前揭底警报只能以固定文字转达。改动节点输入时，必须有测试证明没有泄露。

## 3. 开发纪律

- 小步推进，**单次提交只覆盖一个主题**，不夹带无关重构。
- 每次功能或缺陷改动必须同步补齐对应回归测试，保留 Stage 1–8 与 P1–P5 的历史边界断言，不得削弱既有校验。
- 涉及存储契约的变更必须同步更新 `scripts/check_invariants.py` 的 AST 守卫规则。
- 章节 Markdown 导出仅作为 CLI 按需导出功能保留，不得作为运行时数据源。
- 规则只写在本文件；`CLAUDE.md` 导入本文件，只放 Claude Code 专用说明。`.claude/skills/` 是 `.agents/skills/` 的副本，修改时两处一起改。
- 提交说明用英文，格式为 `type(scope): summary`，例如 `fix(cli): ...`。

## 4. 提交与推送前必跑门禁

- **只改 Markdown 文档**：提交和推送前都只跑第 1 项。
- **提交代码前**：跑第 1 项和相关测试。
- **推送前**：对最终版代码跑一次两项全套，包括加载真实向量模型的慢测试。
- **例外**：改动表结构（含默认值）、存储层、向量模型、章节提交或调度并发时，提交前就跑全套，因为出错可能损坏数据。

以上检查必须全部通过，才能提交或推送。

```bash
# 1. AST 静态架构不变量检查（必须 0 violations）
PYTHONPATH=src .venv/bin/python scripts/check_invariants.py

# 2. 全部测试
TEST_DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test .venv/bin/pytest -q
```

额外要求：
- 测试仅允许连接独立测试库 `TEST_DATABASE_URL`（如 `ai_novel_test`），禁止指向开发或生产库。
- 测试会清空测试库：同一时间只能跑一套数据库测试，也不要在里面存放想保留的内容。不设 `TEST_DATABASE_URL` 时，pytest 也会连本机的 `ai_novel_test`，同样算一套。
- 变更 Schema 时必须验证 `alembic upgrade head` 与回滚路径无报错。

## 5. 本地文件、花费与推送

- 禁止修改、提交或泄露真实环境配置与运行数据：`.env`、`.env.prod.local`、`workspace/`、`workspace_prod_test/`。
- `.audit/` 存放本地审查记录与交接文档（已 gitignore），不纳入功能代码提交。
- 调用付费 API 前，先说明预计花费和上限，征得用户同意。
- 每次 `git push` 都要用户明确同意，同意只对当次说明的内容有效。
- 未经用户明确要求，不执行 `git push --force`、不改写已推送历史、不删除 `legacy/wow-postgresql-zh`、`legacy/sqlite-zh` 分支或 `v1.0-sqlite` 标签。
