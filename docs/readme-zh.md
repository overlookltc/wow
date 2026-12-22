# AI Novel 中文说明

这是一套基于 **PostgreSQL 16 + `pgvector`** 的无状态自动连载小说系统。你用命令行创建项目、确认开书、生成章节并按需导出 Markdown；读者通过 HTTP 接口阅读、投票和保存进度。

生成的小说为**英文**，面向美国读者。需要生成中文小说时，请使用旧版分支 `legacy/wow-postgresql-zh`，并为它准备单独的工作目录和数据库。

英文说明见根目录 [README.md](../README.md)，接口契约见 [后端 API 接口文档](api.md)，架构细节见 [系统架构文档](architecture.md)。

## 环境要求

- Python 3.11 或更高
- Docker（或已运行的 PostgreSQL 16 + `pgvector` 实例）
- DeepSeek API 密钥（用于真实章节生成）
- 首次加载本地 embedding 模型时需要网络

## 安装与启动数据库

在仓库根目录执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

在 `.env` 中填入 `DEEPSEEK_API_KEY` 与 `DATABASE_URL`，不要把 `.env` 提交进 git。Alembic 只读取进程环境变量，执行迁移前要先加载 `.env`：

```bash
docker compose up -d
set -a && source .env && set +a
alembic upgrade head
```

Docker 只在数据卷是新建的时候创建数据库 `ai_novel_en`。沿用旧数据卷时，手动创建一次：

```bash
docker compose exec postgres createdb -U ai_novel ai_novel_en
```

中文旧版使用名为 `ai_novel` 的数据库。两个版本不要连同一个库：这里的迁移可能使旧版报错。

`pip install` 会安装符合 `pyproject.toml` 的最新版本。正式服务器请改用 `uv.lock` 安装测试过的版本（Linux 上使用 CPU 版 PyTorch）：

```bash
uv sync --frozen
.venv/bin/alembic upgrade head
```

修改依赖后执行 `uv lock`，重跑测试并提交 `uv.lock`。

未配置 `DEEPSEEK_API_KEY` 时，生成命令会拒绝写正文。只有显式设置 `AI_NOVEL_FAKE_LLM=1` 才会启用演示假模型，输出不能作为正式章节。

## 配置

| 变量 | 作用 |
| --- | --- |
| `DATABASE_URL` | PostgreSQL 连接串（例如 `postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_en`） |
| `TEST_DATABASE_URL` | 独立测试库连接串（库名必须包含 `test`） |
| `DB_POOL_MIN_SIZE` | 连接池最小连接数，默认 `2` |
| `DB_POOL_MAX_SIZE` | 连接池最大连接数，至少为 `2`，默认 `20` |
| `DEEPSEEK_API_KEY` | DeepSeek 密钥，生成章节时必填 |
| `DEEPSEEK_MODEL` | 模型名，默认 `deepseek-flash` |
| `DEEPSEEK_BASE_URL` | 任意 OpenAI 兼容服务的地址，默认 `https://api.deepseek.com`。换服务商时，Key、模型名和地址要一起改 |
| `DEEPSEEK_MAX_TOKENS` | 单次回答的输出上限，默认 `96000`。所用模型自身上限更低时需要调小 |
| `EMBEDDING_LOCAL_MODEL` | 本地 embedding 模型，默认 `BAAI/bge-small-en-v1.5`（384 维） |
| `AI_NOVEL_FAKE_LLM` | 设为 `1` 时启用演示假模型 |

`l3_chunks.embedding` 列维度为 `vector(384)`，使用内积索引 `vector_ip_ops`，所以换用的 embedding 模型也必须是 384 维。不同模型的向量不能互相比较。换模型之后，或者升级迁移 `0004` 之前建的数据库之后，要用已发布章节重建索引：

```bash
ai-novel reindex <project_id>
ai-novel reindex --all
```

重建之前仍可继续写新章节，但检索会跳过旧段落，并给出警告。

## 开一本小说

```bash
ai-novel init a clerk finds an extra person on the store camera
```

故事方向请用英文写。项目 ID 默认取自它的开头，上例是 `a_clerk_finds_an_extra_person_on_the`。读者会在链接里看到这个 ID，建议自己起一个：

```bash
ai-novel init --id night_clerk a clerk finds an extra person on the store camera
```

初始化先在内存中完成 4 步 LLM 调用，全部通过后在单个 PostgreSQL 事务内写入项目记录、13 个默认 L2 模块和初始 L1 缓冲。随后确认开书：

```bash
ai-novel confirm <project_id> --window 20:00-23:00 --max-chapters 1
```

`--window` 使用 `HH:MM-HH:MM`。传入 `none` 表示取消时间窗限制。时间窗与其他连载项目重叠时可加 `--force` 覆盖。

不带项目名时，`init`、`confirm`、`config`、`continue`、`delete` 会进入交互选择。

## 生成与导出章节

生成下一章：

```bash
ai-novel continue <project_id>
```

指定下一章章号（必须等于 `current_chapter + 1`）：

```bash
ai-novel run <project_id> 2
```

运行一轮调度（基于 `FOR UPDATE SKIP LOCKED` 与 PG advisory lock）：

```bash
ai-novel run-cycle
```

`schedule` 与 `run-cycle` 等价。查看项目状态：

```bash
ai-novel status
```

按需将已发布章节导出为 Markdown（运行时数据源始终是 PostgreSQL）：

```bash
ai-novel export <project_id> --out ./exports/<project_id>
```

未确认的项目不能生成。达到当日上限后，`continue` 和 `run` 会停止。质量门控连续失败后项目转为 `suspended`，可修复后再次执行 `continue`。

## 维护、配置和删除

修改时间窗、每日章数上限或书名（仅更新对应字段，不覆盖并发提交的进度）：

```bash
ai-novel config <project_id> --window 21:00-01:00 --max-chapters 2 --title "New Title"
```

维护单本或全部项目：

```bash
ai-novel maintain <project_id>
ai-novel maintain --all
```

删除项目会在单个事务中级联删除章节、记忆、互动、队列及 `user_interactions` 中的关联记录。不加 `--force` 时需输入 `DELETE` 确认：

```bash
ai-novel delete <project_id>
```

## 启动阅读接口

```bash
ai-novel serve --host 127.0.0.1 --port 8001
```

健康检查：

```bash
curl -s http://127.0.0.1:8001/health
```

`POST /api/users` 返回 `api_token`，写进度与投票请求需在请求头携带 `X-User-Token`。`GET /api/users/{user_id}` 不返回 token。旧用户若 token 为空，可在本机执行：

```bash
ai-novel user get <user_id>
```

## 读者互动命令

```bash
ai-novel interact choices <project_id>
ai-novel interact vote <user_id> <choice_id> <option_id>
ai-novel interact close <choice_id>
ai-novel interact polls <project_id>
ai-novel interact poll create <project_id>
ai-novel interact heat <project_id>
```

CLI 投票不走 HTTP token；HTTP 投票必须携带 `X-User-Token`。

## 测试与检查

```bash
PYTHONPATH=src .venv/bin/python scripts/check_invariants.py
TEST_DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test .venv/bin/pytest -m "not slow"
TEST_DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test .venv/bin/pytest -m slow
```

## 开源协议

本项目基于 [MIT 协议](../LICENSE) 开源。DeepSeek API 与本地 embedding 模型等第三方服务遵循各自条款。
