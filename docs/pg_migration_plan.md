# PostgreSQL + pgvector 全量存储迁移设计方案

> **适用基线**：`master` (`d63a939`, Stage 8 审查闭环后)
> **目标**：一次性将当前“全局 `platform.db` + 单书 `novel.db` + 本地文件（`manifest.json` / `chapters/*.md` / `l1_buffer` / `l2_nusg` / `l3_rag_index` / FAISS / `.interact_index.json` / `scheduler_config.json`）”的混合存储，统一收口到 **PostgreSQL 16 + `pgvector`**，实现应用层无状态化、多实例水平扩展与单事务 ACID 强一致。

---

## 1. 迁移目标与架构原则

1. **单一真相源（Single Source of Truth）**：所有运行时业务数据（项目元数据、章节正文、L1/L2/L3 记忆、向量、读者与互动、调度队列与配置）统一存放在同一个 PostgreSQL 实例中，彻底消除单机文件耦合。
2. **应用层完全无状态**：FastAPI 读者服务、后台定时生成 Worker 与 CLI 均仅依赖 `DATABASE_URL`，支持拆机部署与多实例横向扩展。
3. **单事务 ACID 替代跨文件补偿**：章节提交（`final_commit`）将章节写入、项目进度更新、L1/L2/L3 记忆写入、队列记账放进同一个 PG 事务，任意步骤失败自动回滚，淘汰跨文件快照回滚机制（`CommitGuard`）。
4. **数据库原生并发控制替代本地文件锁**：用 `SELECT ... FOR UPDATE SKIP LOCKED` 与 `pg_try_advisory_lock` 替代本地 `FileLock`。
5. **保留 Markdown 导出能力**：章节正文以 `chapters.content` 为唯一数据源，本地 `.md` 文件降级为按需导出产物（`cli export <project_id>`），不再参与运行时读写。

---

## 2. 技术栈与依赖变更

| 维度 | 选型 | 说明 |
| :--- | :--- | :--- |
| 数据库 | PostgreSQL 16 + `pgvector` | 本地开发与 CI 统一使用 `pgvector/pgvector:1.0.0-pg16` 容器镜像 |
| Python 驱动与连接池 | `psycopg[binary,pool]>=3.2` + `pgvector>=0.3` | 延续当前原生 SQL Repository 风格，使用 `dict_row` 与 `register_vector`，改动最小且零 ORM 黑盒 |
| Schema 迁移 | `alembic>=1.14` | 替代手写 `db/schema.py` 的 `ALTER TABLE`、文件锁初始化与历史时间清洗逻辑 |
| 移除依赖 | `faiss-cpu`、`filelock` | 向量检索由 `pgvector` 接管，进程互斥由 PG 锁接管 |
| 时间类型 | `TIMESTAMPTZ` | 全库统一 UTC 带时区存储，彻底消除 SQLite ISO 字符串解析与 naive timestamp 问题 |
| 嵌入模型维度 | 默认 `vector(512)` | 对应 `BAAI/bge-small-zh-v1.5`（已做 L2 归一化，内积 `<#>` 等价于余弦相似度）；启动时校验 `encoder_dimension()` 与数据库列维度一致 |

环境变量收敛：
- 新增必填：`DATABASE_URL`（例如 `postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel`）
- 新增可选：`DB_POOL_MIN_SIZE`（默认 `2`）、`DB_POOL_MAX_SIZE`（默认 `20`）、`TEST_DATABASE_URL`（测试库连接串）
- `AI_NOVEL_WORKSPACE` 降级为可选导出/临时目录，不再承担主数据存储职责。

---

## 3. 完整建表 DDL（PostgreSQL 16 + pgvector）

以下 DDL 可直接作为 Alembic 初始迁移（`0001_initial_schema`）的核心建表脚本：

```sql
-- ============================================================
-- 0. 扩展与通用函数
-- ============================================================
CREATE EXTENSION IF NOT EXISTS vector;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- 1. 全局调度配置（替代 scheduler_config.json）
-- ============================================================
CREATE TABLE scheduler_config (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    timezone TEXT NOT NULL DEFAULT 'America/Los_Angeles',
    cooldown_minutes DOUBLE PRECISION NOT NULL DEFAULT 5.0 CHECK (cooldown_minutes >= 0),
    lock_timeout_minutes DOUBLE PRECISION NOT NULL DEFAULT 30.0 CHECK (lock_timeout_minutes > 0),
    default_window_hours DOUBLE PRECISION NOT NULL DEFAULT 4.0 CHECK (default_window_hours > 0),
    extra JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_scheduler_config_updated_at
BEFORE UPDATE ON scheduler_config
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 2. 项目主表（替代 manifest.json）
-- ============================================================
CREATE TABLE projects (
    project_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('init', 'serializing', 'suspended', 'completed')),
    title TEXT NOT NULL,
    genre TEXT NOT NULL,
    synopsis TEXT NOT NULL DEFAULT '',
    tags TEXT[] NOT NULL DEFAULT '{}',
    season TEXT NOT NULL DEFAULT '第一季',
    update_schedule TEXT NOT NULL DEFAULT '每周一更',
    schedule JSONB NOT NULL DEFAULT '{
        "frequency_hours": 24,
        "preferred_time_window": null,
        "max_chapters_per_day": 1
    }'::jsonb,
    progress JSONB NOT NULL DEFAULT '{
        "current_chapter": 0,
        "total_published_words": 0
    }'::jsonb,
    quality_gate JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    confirmed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_projects_status ON projects (status);

CREATE TRIGGER trg_projects_updated_at
BEFORE UPDATE ON projects
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 3. 章节正文表（替代 chapters/CH_NNN.md）
-- ============================================================
CREATE TABLE chapters (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL CHECK (seq > 0),
    chapter_id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    word_count INTEGER NOT NULL CHECK (word_count >= 0),
    status TEXT NOT NULL DEFAULT 'published' CHECK (status IN ('draft', 'published')),
    fallbacks TEXT[] NOT NULL DEFAULT '{}',
    published_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, seq),
    UNIQUE (project_id, chapter_id)
);

CREATE INDEX idx_chapters_project_published ON chapters (project_id, seq DESC)
    WHERE status = 'published';

-- ============================================================
-- 4. L2 全局状态记忆（替代 l2_nusg/*.json）
-- ============================================================
CREATE TABLE l2_documents (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    module_name TEXT NOT NULL,
    ams_version TEXT NOT NULL DEFAULT '1.0',
    agent_id TEXT NOT NULL,
    module_type TEXT NOT NULL DEFAULT 'L2_GLOBAL_STATE',
    updated_by TEXT NOT NULL,
    data_freshness TEXT NOT NULL DEFAULT 'high',
    downstream_dependencies TEXT[] NOT NULL DEFAULT '{}',
    upstream_dependencies TEXT[] NOT NULL DEFAULT '{}',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    update_timestamp TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, module_name)
);

CREATE INDEX idx_l2_documents_payload_gin ON l2_documents USING GIN (payload);

-- L2 历史冷归档（替代 l2_nusg/archive/*_full.json 与 *_summary.json）
CREATE TABLE l2_archives (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    module_name TEXT NOT NULL,
    array_field TEXT NOT NULL,
    entries JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, module_name, array_field)
);

CREATE TRIGGER trg_l2_archives_updated_at
BEFORE UPDATE ON l2_archives
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 5. L1 短期记忆与章节摘要（替代 l1_buffer/*.json）
-- ============================================================
CREATE TABLE l1_buffers (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    beat_sheet_history JSONB NOT NULL DEFAULT '[]'::jsonb,
    event_nodes JSONB NOT NULL DEFAULT '[]'::jsonb,
    recent_prose JSONB NOT NULL DEFAULT '[]'::jsonb,
    compressed_history JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_l1_buffers_updated_at
BEFORE UPDATE ON l1_buffers
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE chapter_summaries (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    chapter_id TEXT NOT NULL,
    summary JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, chapter_seq),
    UNIQUE (project_id, chapter_id)
);

-- ============================================================
-- 6. L3 语义检索与向量库（替代 vectors.faiss + vectors.meta.json + documents.json）
-- ============================================================
CREATE TABLE l3_chunks (
    id BIGSERIAL PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    partition TEXT NOT NULL DEFAULT 'prose',
    doc_id TEXT,
    chapter_seq INTEGER,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(512),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX idx_l3_chunks_partition_doc
    ON l3_chunks (project_id, partition, doc_id)
    WHERE doc_id IS NOT NULL;
CREATE INDEX idx_l3_chunks_project_partition ON l3_chunks (project_id, partition);
CREATE INDEX idx_l3_chunks_project_chapter ON l3_chunks (project_id, chapter_seq);
CREATE INDEX idx_l3_chunks_metadata_gin ON l3_chunks USING GIN (metadata);
-- bge-small-zh-v1.5 向量已 L2 归一化，使用内积索引（查询操作符 <#>）
CREATE INDEX idx_l3_chunks_embedding_hnsw
    ON l3_chunks USING hnsw (embedding vector_ip_ops)
    WITH (m = 16, ef_construction = 64);

-- ============================================================
-- 7. 发布调度队列与生成检查点（替代 novel.db 的 queue & checkpoints）
-- ============================================================
CREATE TABLE publishing_queue (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    scheduled_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'paused', 'error')),
    last_run_at TIMESTAMPTZ,
    last_chapter_seq INTEGER,
    chapters_today INTEGER NOT NULL DEFAULT 0 CHECK (chapters_today >= 0),
    today_date DATE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_publishing_queue_due
    ON publishing_queue (scheduled_at)
    WHERE status = 'pending';

CREATE TRIGGER trg_publishing_queue_updated_at
BEFORE UPDATE ON publishing_queue
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 迁移 0002_queue_failure_backoff 另增三列（失败重试间隔）：
--   consecutive_failures INTEGER NOT NULL DEFAULT 0 CHECK (consecutive_failures >= 0)
--   last_failed_at TIMESTAMPTZ
--   last_error TEXT

CREATE TABLE checkpoints (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    state JSONB NOT NULL DEFAULT '{}'::jsonb,
    l2_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, chapter_seq)
);

-- ============================================================
-- 8. 用户、阅读进度与互动（原 platform.db + novel.db 互动表统一入单库）
-- ============================================================
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    openid TEXT UNIQUE,
    nickname TEXT,
    avatar_url TEXT,
    settings JSONB NOT NULL DEFAULT '{}'::jsonb,
    api_token TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_users_updated_at
BEFORE UPDATE ON users
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE reading_progress (
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL DEFAULT 0 CHECK (chapter_seq >= 0),
    chapter_title TEXT NOT NULL DEFAULT '',
    percent INTEGER NOT NULL DEFAULT 0 CHECK (percent BETWEEN 0 AND 100),
    last_read_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, project_id)
);

CREATE INDEX idx_reading_progress_project ON reading_progress (project_id);

CREATE TABLE plot_choices (
    choice_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    chapter_title TEXT,
    question TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'resolved', 'closed')),
    deadline TIMESTAMPTZ,
    total_votes INTEGER NOT NULL DEFAULT 0 CHECK (total_votes >= 0),
    winner_option_id TEXT,
    options JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_plot_choices_project_status ON plot_choices (project_id, status);
CREATE INDEX idx_plot_choices_project_chapter ON plot_choices (project_id, chapter_seq);

CREATE TABLE plot_votes (
    vote_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    choice_id TEXT NOT NULL REFERENCES plot_choices(choice_id) ON DELETE CASCADE,
    option_id TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    voted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, choice_id)
);

CREATE INDEX idx_plot_votes_choice ON plot_votes (choice_id);
CREATE INDEX idx_plot_votes_project ON plot_votes (project_id);

CREATE TABLE character_polls (
    poll_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    week_label TEXT NOT NULL,
    question TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed')),
    total_votes INTEGER NOT NULL DEFAULT 0 CHECK (total_votes >= 0),
    closed_at TIMESTAMPTZ,
    candidates JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_character_polls_project_week ON character_polls (project_id, week_label);
CREATE INDEX idx_character_polls_project_status ON character_polls (project_id, status);

CREATE TABLE character_votes (
    vote_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    poll_id TEXT NOT NULL REFERENCES character_polls(poll_id) ON DELETE CASCADE,
    candidate_id TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    voted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, poll_id)
);

CREATE INDEX idx_character_votes_poll ON character_votes (poll_id);
CREATE INDEX idx_character_votes_project ON character_votes (project_id);

CREATE TABLE subscriptions (
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, project_id)
);

CREATE TRIGGER trg_subscriptions_updated_at
BEFORE UPDATE ON subscriptions
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE feedbacks (
    feedback_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_feedbacks_user ON feedbacks (user_id);

CREATE TABLE user_interactions (
    interaction_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_user_interactions_user ON user_interactions (user_id, created_at DESC);
```

---

## 4. 核心并发与事务机制设计

### 4.1 单事务 `final_commit`（取代 `CommitGuard`）

所有章节提交写入均接收可选 `conn: psycopg.Connection` 参数，在 `NovelOrchestrator.final_commit()` 外层开启单一事务：

```python
with PGPool.transaction() as conn:
    # 1. 行锁校验项目状态与期望章号，防并发重复提交
    row = conn.execute(
        "SELECT status, progress FROM projects WHERE project_id = %s FOR UPDATE",
        (project_id,),
    ).fetchone()
    # 2. 依次写入 L1 / L2 / L3(pgvector) / chapters / projects.progress / publishing_queue
    ...
# 任一步抛异常自动 ROLLBACK；全部成功原子 COMMIT
```

- 章节提交后的互动创建（`_auto_create_interactions`）仍保持独立事务（best-effort），不因互动失败回滚已发布章节。
- 彻底删除 `CommitGuard` 跨文件快照/回滚与启动恢复逻辑。

### 4.2 分布式调度抢占（取代 `FileLock`）

- **全局调度周期互斥**：单机或多机 Worker 均通过队列行锁抢占到期项目：
  ```sql
  SELECT q.project_id
  FROM publishing_queue q
  JOIN projects p ON p.project_id = q.project_id
  WHERE q.status = 'pending'
    AND q.scheduled_at <= now()
    AND p.status IN ('serializing', 'suspended')
  ORDER BY q.scheduled_at ASC
  FOR UPDATE OF q SKIP LOCKED
  LIMIT 1;
  ```
- **单项目配置/人工续写互斥**：使用事务级或会话级 Advisory Lock：
  `SELECT pg_try_advisory_lock(hashtextextended(%s, 0));`
  进程异常退出时连接断开，PG 自动释放会话级 Advisory Lock，不会残留死锁文件。

### 4.3 `pgvector` 语义检索与维度守卫

- 检索 SQL（替代 `VectorStore.search` 全量扫描 + Python 过滤）：
  ```sql
  SELECT id, doc_id, chapter_seq, content, metadata,
         -(embedding <#> %s::vector) AS score
  FROM l3_chunks
  WHERE project_id = %s
    AND partition = %s
    AND metadata @> %s::jsonb
  ORDER BY embedding <#> %s::vector
  LIMIT %s;
  ```
- 回滚或重生成章节时直接 `DELETE FROM l3_chunks WHERE project_id = %s AND chapter_seq = %s`。
- `L3Index` 的关键词检索保留在同表 `l3_chunks` 上（用 `ILIKE` 或 `pg_trgm` / 现有 `_score_text` 逻辑），不再维护独立的 `documents.json`。

---

## 5. 逐文件改造对照表

### 5.1 基础设施、配置与脚本

| 文件路径 | 操作类型 | 改造说明 |
| :--- | :--- | :--- |
| `docker-compose.yml` | **新增** | 提供 `pgvector/pgvector:1.0.0-pg16` 本地开发与测试服务（含健康检查与数据卷） |
| `alembic.ini`、`migrations/` | **新增** | Alembic 迁移配置及 `0001_initial_schema.py` 初始建表脚本 |
| `pyproject.toml` | **改造** | 新增 `psycopg[binary,pool]`、`pgvector`、`alembic`；移除 `faiss-cpu`、`filelock` |
| `.env.example` | **改造** | 新增 `DATABASE_URL`、`TEST_DATABASE_URL`、`DB_POOL_MIN_SIZE`、`DB_POOL_MAX_SIZE` |
| `scripts/check_invariants.py` | **改造** | 将原 SQLite/manifest/`l2_nusg` 守卫升级为：禁止绕过连接池直连 `psycopg.connect`、禁止绕过 `L2Store` 直接操作 `l2_documents`、禁止裸 `datetime.now()` |
| `scripts/setup_local_prod_env.sh`、`scripts/run_local_prod_smoke.sh` | **改造** | 改为启动/检查 PG 容器、执行 `alembic upgrade head` 后跑 smoke |
| `scripts/create_mock_interactions.py` | **改造** | 改用 `DATABASE_URL` 通过 PG Repo 写入测试数据 |

### 5.2 数据库核心层（`src/ai_novel/db/`）

| 文件路径 | 操作类型 | 改造说明 |
| :--- | :--- | :--- |
| `src/ai_novel/db/connection.py` | **重写** | 改为 `PGPool`（基于 `psycopg_pool.ConnectionPool` + `register_vector` + `dict_row`），提供 `connection()` 与 `transaction()` 上下文管理器；移除 inode 缓存、软链检查与 SQLite WAL pragma |
| `src/ai_novel/db/schema.py` | **精简/替换** | 建表与迁移交由 Alembic；保留薄封装 `ensure_schema()` 供测试或开发一键初始化 |
| `src/ai_novel/db/project_repo.py` | **新增** | 承接 `projects` 表 CRUD、`progress`/`schedule`/`quality_gate` 原子更新，替代 `manifest.json` 读写 |
| `src/ai_novel/db/chapter_repo.py` | **新增** | 承接 `chapters` 表 CRUD、分页列表、字数汇总与按需 Markdown 导出，替代 `chapters/CH_NNN.md` 扫描 |
| `src/ai_novel/db/user_repo.py` | **改造** | SQL 占位符 `?` → `%s`、`INSERT OR REPLACE` → `ON CONFLICT DO UPDATE`、`JSONB` 读写、去掉 SQLite 特定异常捕获 |
| `src/ai_novel/db/interact_repo.py` | **改造** | 合并原双库操作为单 PG 连接，`plot_choices`/`character_polls` 与 `plot_votes`/`character_votes` 同库事务更新票数 |
| `src/ai_novel/db/queue_repo.py` | **改造** | 改用 PG 语法与 `DATE`/`TIMESTAMPTZ`，新增 `claim_next_due()`（`FOR UPDATE SKIP LOCKED`） |

### 5.3 记忆与检索层（`src/ai_novel/memory/`）

| 文件路径 | 操作类型 | 改造说明 |
| :--- | :--- | :--- |
| `src/ai_novel/memory/l2_store.py` | **改造** | 构造参数由 `project_root: Path` 改为 `project_id: str`（支持注入事务 `conn`），读写 `l2_documents` 表；`directory_size_bytes` 改为查 `pg_column_size(payload)` 汇总 |
| `src/ai_novel/memory/tension_tracker.py` | **改造** | 全面通过 `L2Store` 读写 `Tension_Architecture`，移除直接文件 I/O |
| `src/ai_novel/memory/character_graph.py`、`timeline_engine.py`、`pov_registry.py`、`seed_manager.py` | **改造** | 统一通过 `L2Store` 读写，移除 `project_root` 路径拼接与 `atomic_write_json` |
| `src/ai_novel/memory/data_lifecycle.py` | **改造** | 归档读写 `l2_archives` 表，替代 `l2_nusg/archive/*.json` |
| `src/ai_novel/memory/l1_buffer.py` | **改造** | 滑动窗口读写 `l1_buffers`，章节摘要读写 `chapter_summaries` 表 |
| `src/ai_novel/memory/l1_compressor.py` | **改造** | 从 `chapter_summaries` 读取并写回 `l1_buffers.compressed_history` |
| `src/ai_novel/memory/vector_store.py` | **重写** | 基于 `pgvector` 读写 `l3_chunks`，支持 `add`、`search`（带 `metadata @>` 过滤）、`delete_by_ids`、`delete_where`、`rebuild_from`；移除 FAISS 与 `.bak/.tmp` 逻辑 |
| `src/ai_novel/memory/l3_index.py`、`l3_builder.py` | **改造** | 统一读写 `l3_chunks` 表，移除 `l3_rag_index/documents.json` |
| `src/ai_novel/memory/checkpoint.py` | **改造** | 读写 `checkpoints` 表的 `state` 与 `l2_snapshot` JSONB，移除本地目录拷贝 |
| `src/ai_novel/memory/commit_guard.py` | **退休删除** | 由 PG 单事务 `final_commit` 替代 |
| `src/ai_novel/memory/context_assembly.py`、`selector.py`、`chapter_summary_deriver.py`、`graph_validator.py`、`embedding.py` | **微调/保持** | 仅适配 `project_id` 构造参数；`embedding.py` 保持不变并对外暴露维度供启动校验 |

### 5.4 业务服务、编排、API 与 CLI

| 文件路径 | 操作类型 | 改造说明 |
| :--- | :--- | :--- |
| `src/ai_novel/interact/index.py` | **退休删除** | 单库单表直接按 `choice_id`/`poll_id` 查询，不再需要跨目录 JSON 索引 |
| `src/ai_novel/interact/store.py`、`interact/service.py` | **改造** | 去掉多目录 `InteractRepository` 路由与 `_read_repo` 兜底，直接委派给 PG `InteractRepository` |
| `src/ai_novel/user/store.py`、`user/service.py` | **改造** | 构造不再依赖 `workspace` 路径，直接使用 PG `UserRepository` |
| `src/ai_novel/orchestrator/scheduler_config.py` | **改造** | 读写 `scheduler_config` 单行表，保留所有正负/`NaN` 边界校验 |
| `src/ai_novel/orchestrator/scheduler.py` | **改造** | 用 `FOR UPDATE SKIP LOCKED` + `pg_try_advisory_lock` 替换 `FileLock`；`get_status_table` 改为单库聚合 SQL |
| `src/ai_novel/orchestrator/init_phase.py` | **改造** | 初始化项目记录、默认 `l2_documents`、`l1_buffers` 放入 PG 事务，失败自动回滚（替代 `shutil.rmtree`） |
| `src/ai_novel/orchestrator/app.py` | **改造** | `final_commit` / `_commit_chapter` 收进单一 PG 事务；`_resolve_plot_choice` 单库 JOIN 计票；`_daily_maintenance` 遍历 `projects` 表并保持单项目异常隔离 |
| `src/ai_novel/api/dependencies.py`、`api/server.py` | **改造** | 应用生命周期 `lifespan` 初始化/关闭 `PGPool`；`resolve_project` 改查 `projects` 表 |
| `src/ai_novel/api/routes/novels.py`、`chapters.py`、`choices.py`、`polls.py`、`users.py`、`stats.py` | **改造** | 全部改读 PG Repo；移除 `chapters.py` 文件名扫描与 `parse_frontmatter` 依赖 |
| `src/ai_novel/cli.py` | **改造** | 去掉 `--workspace` 主数据依赖，改读 `DATABASE_URL`；新增 `export <project_id> --out <dir>` 按需导出 Markdown |
| `src/ai_novel/utils.py` | **精简** | 保留 `extract_json`、`validate_path_segment`、`parse_frontmatter`（供导出/导入工具用）；逐步下线 `load_project_manifest`、`iter_safe_project_dirs`、`resolve_project_location` |

---

## 6. 分阶段实施路线与验收标准

为控制单次提交风险，按底层到上层拆为 5 个 Stage，每个 Stage 独立提交并通过 CI：

### Stage P1：PG 基础设施、Alembic 与连接池
- **内容**：新增 `docker-compose.yml`、Alembic 配置与 `0001_initial_schema` 全量迁移脚本、实现 `db/pg_pool.py`、新增 `tests/conftest.py` PG 测试夹具。
- **验收**：`docker compose up -d` 启动 PG 16 + `pgvector`；`alembic upgrade head` 与 `alembic downgrade base` 往返无报错；连接池读写与 `vector(512)` 存取单测通过。

### Stage P2：读者、互动、队列与调度配置层迁移
- **内容**：迁移 `user_repo`、`interact_repo`、`queue_repo`、`scheduler_config` 到 PG；删除 `interact/index.py`；同步改造 `api/routes/users.py`、`choices.py`、`polls.py`、`stats.py`。
- **验收**：读者注册/鉴权、进度上下界、投票防重、加权计票、互动记录、队列只读与 `SKIP LOCKED` 抢占测试全部通过。

### Stage P3：项目元数据与章节正文层迁移
- **内容**：新增 `project_repo`、`chapter_repo`，替换 `manifest.json` 与 `chapters/CH_NNN.md`；改造 `api/routes/novels.py`、`chapters.py` 及 `cli.py`（含 `cli export` 导出 Markdown）。
- **验收**：小说列表/详情/章节分页/全文 API 与 CLI 全部脱盘运行；Markdown 导出格式与原 frontmatter 规范一致。

### Stage P4：L1 / L2 / L3 记忆与 `pgvector` 迁移
- **内容**：改造 `L2Store`、各记忆引擎（`CharacterGraph`、`TimelineEngine`、`POVRegistry`、`TensionTracker`、`DataLifecycle`）、`L1Buffer`、`L1Compressor`、`CheckpointManager`、`L3Index` 与 `VectorStore`（切 `pgvector` 并移除 `faiss-cpu`）。
- **验收**：全套记忆读写、归档、压缩、语义检索（含 `metadata` 过滤与按章节删除）在 PG + `pgvector` 下全部通过，且启动维度校验生效。

### Stage P5：编排器事务化、分布式调度锁与守卫升级
- **内容**：`NovelOrchestrator.init_project` 与 `final_commit` 收进单一 PG 事务；删除 `CommitGuard` 与 `filelock` 依赖；升级 `scripts/check_invariants.py` 与全量回归测试；更新 `docs/architecture.md` 与 `docs/api.md`。
- **验收**：模拟 `_commit_chapter` 中途抛错验证全表零残留回滚；双 Worker 并发调用 `run_cycle` 验证同一项目不重复生成；`check_invariants.py` 0 violations；全量 pytest 通过。

---

## 7. 测试隔离与开发规范

1. **独立测试库**：本地与 CI 使用单独的 `ai_novel_test` 数据库（`TEST_DATABASE_URL`），绝不复用开发库。
2. **高速测试隔离**：pytest `session` 级执行一次 `alembic upgrade head`；每个测试用例结束后执行 `TRUNCATE TABLE users, projects, scheduler_config RESTART IDENTITY CASCADE`（单次耗时 < 5ms），既保证跨连接/多事务并发测试真实有效，又保持全量测试套件快速运行。
3. **保留业务语义回归**：原有 Stage 1–8 的边界与回归测试用例全部保留业务断言，仅将底层临时文件/SQLite 夹具替换为 PG fixture，确保历史修复不回退。
