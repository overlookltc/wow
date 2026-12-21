# AGENTS.md — `ai-novel-deepagents` (`wow`)

本文件为所有在本仓库工作的 AI 编码代理与协作者提供统一的架构铁律、迁移主线与提交门禁。详细架构与迁移蓝图请查阅索引文档，勿在本文件重复拷贝。

## 1. 仓库状态与当前主线

- **当前主线（`master`）**：按 `docs/pg_migration_plan.md` 分 5 个 Stage（`Stage P1` → `Stage P5`）推进全量 **PostgreSQL 16 + `pgvector`** 存储迁移，目标为应用层完全无状态化与单事务 ACID。
- **旧版归档**：SQLite + FAISS 稳定版（Stage 8, 815 passed）已封存在分支 `legacy/sqlite` 与不可变标签 `v1.0-sqlite`。**禁止**在 `master` 中复制旧目录或继续引入新的本地文件存储旁路。
- **核心参考文档**：
  - `docs/pg_migration_plan.md`：PG + `pgvector` 全量建表 DDL、逐文件改造对照表与 Stage P1–P5 验收标准（迁移阶段最高权威）。
  - `docs/architecture.md`：Agent 编排、L1/L2/L3 记忆分层与质量门控架构。
  - `docs/api.md`：读者侧 HTTP API 契约。

## 2. 不可违背的架构铁律

1. **禁止绕过统一存储抽象**：
   - 数据库连接必须走统一入口（迁移前：`ai_novel.db.connection.DBManager`；PG 阶段：`PGPool`），禁止在业务代码里直接调用 `sqlite3.connect()` 或 `psycopg.connect()`。
   - L2 全局状态（含 `Tension_Architecture`、`Psycho_Matrix` 等）必须通过 `L2Store` 读写，禁止在 `memory/` 包外拼接 `l2_nusg` 路径或裸写 `l2_documents`。
   - 项目元数据必须走统一加载/仓库层（迁移前：`load_project_manifest()`；PG 阶段：`ProjectRepository`），禁止业务代码裸读 `manifest.json` 或直接调用 `ProjectManifest.model_validate_json()`。
2. **时间与时区**：
   - 禁止在持久层和调度逻辑中使用裸 `datetime.now()`；所有时间戳必须显式使用 UTC（`datetime.now(timezone.utc)`），PG 表统一使用 `TIMESTAMPTZ`。
3. **不可信输入边界（LLM 输出、外部配置与索引）**：
   - 解析 LLM JSON 必须拒绝 `NaN` / `Infinity` / `-Infinity`；质量门控（`factory/quality_gate.py`）必须用 `math.isfinite` 拦截非数值与 `bool`，不得静默放行。
   - 写入 Markdown / frontmatter 的标题必须过滤 `[\r\n]+` 防注入；解析关系/状态字符串需兼容中英文分隔符并校验非空。
   - 配置数值（如超时、冷却时间）必须校验有限性与上下界；非核心缓存/索引损坏时须记录告警并安全降级，不得直接崩溃读路径。
4. **鉴权顺序与并发安全**：
   - 需要用户身份的 API 路由必须**先执行 `require_user()` 鉴权**，再解析项目或查询业务数据，防止未认证探测。
   - 只读 `SELECT` 禁止包裹写事务（如 `BEGIN IMMEDIATE`）；跨项目批处理/日常维护必须做**单项目异常隔离**。
   - PG 迁移后：章节提交（`final_commit`）收口到单一 PG 事务；调度抢占使用 `FOR UPDATE SKIP LOCKED` 与 `pg_try_advisory_lock`，禁止重新引入本地 `FileLock`。
5. **嵌入维度一致性**：
   - 默认本地嵌入模型为 `BAAI/bge-small-zh-v1.5`（512 维，L2 归一化，`pgvector` 使用内积 `<#>` 与 `vector_ip_ops`）。修改模型维度前必须同步处理表结构迁移与向量重建。

## 3. 迁移推进纪律（Stage P1 – P5）

- 严格按 `docs/pg_migration_plan.md` 第 6 节的 Stage 顺序小步推进，**单次提交只覆盖当前 Stage 范围**，不跨 Stage 夹带无关重构。
- 每个 Stage 必须同步补齐对应回归测试，保留 Stage 1–8 的历史边界断言，不得削弱既有校验。
- 涉及存储契约变更的 Stage 必须同步更新 `scripts/check_invariants.py` 的 AST 守卫规则。
- 章节 Markdown 导出仅作为 CLI 按需导出功能保留，不得作为运行时数据源。

## 4. 提交前必跑门禁

每次改动提交前，必须确认以下检查全部通过：

```bash
# 1. AST 静态架构不变量检查（必须 0 violations）
PYTHONPATH=src python3 scripts/check_invariants.py

# 2. 单元测试与回归测试
.venv/bin/pytest -m "not slow" -q
```

进入 PG 迁移阶段后，额外要求：
- 测试仅允许连接独立测试库 `TEST_DATABASE_URL`（如 `ai_novel_test`），禁止指向开发或生产库。
- 变更 Schema 时必须验证 `alembic upgrade head` 与回滚路径无报错。

## 5. 禁止触碰的本地文件

- 禁止修改、提交或泄露真实环境配置与运行数据：`.env`、`.env.prod.local`、`workspace/`、`workspace_prod_test/`。
- `.audit/` 为本地审查记录目录（已 gitignore），不纳入功能代码提交。
- 未经用户明确要求，不执行 `git push --force`、不改写已推送历史、不删除 `legacy/sqlite` 分支或 `v1.0-sqlite` 标签。
