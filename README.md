# AI Novel

Automated novel serialization backed by **PostgreSQL 16 + `pgvector`**. The CLI creates a project, confirms its schedule, generates chapters in atomic transactions, and exports Markdown on demand. Readers use the stateless HTTP API to browse chapters, vote, and save reading progress.

Novels are written in English for US readers. The earlier Chinese-language version lives on the `legacy/wow-postgresql-zh` branch and needs its own working copy and database.

[中文文档](docs/readme-zh.md)

## Requirements

- Python 3.11 or newer
- Docker (or a running PostgreSQL 16 instance with the `pgvector` extension)
- A DeepSeek API key for real chapter generation
- Network access the first time the local embedding model loads

## Install and start PostgreSQL

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` and `DATABASE_URL` in `.env`. Do not commit `.env`. Alembic reads only the process environment, so load `.env` first:

```bash
docker compose up -d
set -a && source .env && set +a
alembic upgrade head
```

Docker creates the database `ai_novel_en` only when its volume is new. With an older volume, create it once:

```bash
docker compose exec postgres createdb -U ai_novel ai_novel_en
```

The legacy Chinese version uses a database called `ai_novel`. Never point both versions at the same one: migrations made here can break the old version.

`pip install` picks the newest versions that satisfy `pyproject.toml`. On a server, install the tested versions from `uv.lock` instead (on Linux this uses the CPU build of PyTorch):

```bash
uv sync --frozen
.venv/bin/alembic upgrade head
```

After changing dependencies, run `uv lock`, rerun the tests, and commit `uv.lock`.

Without `DEEPSEEK_API_KEY`, generation commands refuse to write chapter text. Set `AI_NOVEL_FAKE_LLM=1` only for a local smoke demo. That mode does not produce real prose.

## Configuration

| Variable | Role |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection URL (for example `postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_en`) |
| `TEST_DATABASE_URL` | Isolated PostgreSQL URL for pytest (database name must contain `test`) |
| `DB_POOL_MIN_SIZE` | Minimum `psycopg_pool` connections. Default `2` |
| `DB_POOL_MAX_SIZE` | Maximum `psycopg_pool` connections, at least `2`. Default `20` |
| `DEEPSEEK_API_KEY` | DeepSeek key. Required for chapter generation |
| `DEEPSEEK_MODEL` | Model name. Default `deepseek-flash` |
| `DEEPSEEK_BASE_URL` | Address of any OpenAI-compatible service. Default `https://api.deepseek.com`. For another service, set the key, the model, and this URL together |
| `DEEPSEEK_MAX_TOKENS` | Output limit per reply. Default `96000`. Lower it for a model whose own cap is smaller |
| `EMBEDDING_LOCAL_MODEL` | Local embedding model. Default `BAAI/bge-small-en-v1.5` (384 dimensions) |
| `AI_NOVEL_FAKE_LLM` | Set to `1` to use the demo fake LLM |

The `l3_chunks.embedding` column is `vector(384)` with `vector_ip_ops`, so another embedding model must have 384 dimensions too. Vectors from different models cannot be compared. After you change the model, or upgrade a database created before migration `0004`, rebuild the index from the published chapters:

```bash
ai-novel reindex <project_id>
ai-novel reindex --all
```

Until then new chapters are still written, but searches skip the older passages and a warning says so.

## Create a novel

```bash
ai-novel init a clerk finds an extra person on the store camera
```

The project ID comes from the start of the idea, here `a_clerk_finds_an_extra_person_on_the`. Readers see it in links, so name it yourself when you can:

```bash
ai-novel init --id night_clerk a clerk finds an extra person on the store camera
```

The command runs the four init steps in memory and commits the project, default L2 modules, and initial L1 buffer in one PostgreSQL transaction. Then confirm the project:

```bash
ai-novel confirm <project_id> --window 20:00-23:00 --max-chapters 1
```

`--window` uses `HH:MM-HH:MM`. Pass `none` to clear the window. Add `--force` to override an overlapping schedule window.

Omit the project id on `init`, `confirm`, `config`, `continue`, or `delete` to open an interactive picker.

## Generate and export chapters

Write the next chapter:

```bash
ai-novel continue <project_id>
```

Generate a specific next chapter number (`current_chapter + 1`):

```bash
ai-novel run <project_id> 2
```

Run one scheduler cycle (uses `FOR UPDATE SKIP LOCKED` and PostgreSQL advisory locks):

```bash
ai-novel run-cycle
```

`schedule` is an alias for `run-cycle`. Show project status:

```bash
ai-novel status
```

Export published chapters to Markdown on demand:

```bash
ai-novel export <project_id> --out ./exports/<project_id>
```

An unconfirmed project cannot generate. `continue` and `run` stop at the daily cap. After repeated quality-gate failures the project becomes `suspended` until you run `continue` again.

## Serve the reader API

```bash
ai-novel serve --host 127.0.0.1 --port 8001
```

```bash
curl -s http://127.0.0.1:8001/health
```

`POST /api/users` returns `api_token`. Send that value as `X-User-Token` on progress writes and votes. `GET /api/users/{user_id}` omits the token. Recover an empty token on this machine with:

```bash
ai-novel user get <user_id>
```

See [docs/api.md](docs/api.md) for routes, fields, and error codes. See [docs/architecture.md](docs/architecture.md) for the chapter pipeline, memory layers, and PostgreSQL schema.

## Tests and checks

```bash
PYTHONPATH=src .venv/bin/python scripts/check_invariants.py
TEST_DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test .venv/bin/pytest -m "not slow"
TEST_DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test .venv/bin/pytest -m slow
```

`pytest -m "not slow"` skips tests that load the real local embedding model. `pytest -m slow` runs only those tests.

## Documentation

- [中文文档](docs/readme-zh.md)
- [Backend API](docs/api.md)
- [Architecture](docs/architecture.md)

## License

This project is licensed under the [MIT License](LICENSE). Third-party services and models (such as the DeepSeek API and local embedding models) are governed by their own terms.
