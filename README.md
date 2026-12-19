# AI Novel

Local system for automated novel serialization. The CLI creates a project, confirms it, and generates chapters. Readers use the HTTP API to fetch chapters, vote, and save progress.

[中文文档](docs/readme-zh.md)

## Requirements

- Python 3.11 or newer
- A DeepSeek API key for real generation
- Network access on first load of the local embedding model

## Install

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env`. Do not commit `.env`.

Without a key, generation commands refuse to write chapter text. Set `AI_NOVEL_FAKE_LLM=1` only for a local demo. That path does not produce real prose.

## Configuration

| Variable | Role |
| --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek key. Required for generation |
| `DEEPSEEK_MODEL` | Model name. Default `deepseek-flash` |
| `AI_NOVEL_WORKSPACE` | Workspace path. Default `workspace` |
| `EMBEDDING_LOCAL_MODEL` | Local embedding model. Default `BAAI/bge-small-zh-v1.5` |
| `AI_NOVEL_FAKE_LLM` | Set to `1` to use the demo fake LLM |

Choose the embedding model before the first chapter. A model with a different vector size will not match an existing L3 index.

## Create a novel

```bash
ai-novel init a clerk finds an extra person on the store camera
```

Read `project_proposal.md` in the new project directory, then confirm:

```bash
ai-novel confirm <project_id> --window 20:00-23:00 --max-chapters 1
```

`--window` uses `HH:MM-HH:MM`. Pass `none` to drop the window. If the window overlaps another serializing novel, the command lists the conflict. Add `--force` to keep the overlap.

`init`, `confirm`, `config`, `continue`, and `delete` open an interactive picker when you omit the project id.

## Generate chapters

Write the next chapter:

```bash
ai-novel continue <project_id>
```

`run` requires the next chapter number:

```bash
ai-novel run <project_id> 2
```

Run one scheduler cycle:

```bash
ai-novel run-cycle
```

`schedule` is the same command. A cycle writes at most one chapter. If no project is inside its window, the command prints idle and exits. If a `manifest.json` cannot be parsed, the command prints an error and exits 1.

Show project status:

```bash
ai-novel status
```

If a `manifest.json` cannot be parsed, the command prints an error and exits 1.

An unconfirmed project cannot generate. `continue` and `run` stop after the daily chapter cap. After repeated quality-gate failures the project becomes `suspended` until you `continue` again.

## Serve the reader API

```bash
ai-novel serve --host 127.0.0.1 --port 8001
```

```bash
curl -s http://127.0.0.1:8001/health
```

`POST /api/users` returns `api_token`. Send that value as `X-User-Token` on progress writes and votes. `GET /api/users/{user_id}` does not return the token. On this machine you can recover a missing token with:

```bash
ai-novel user get <user_id>
```

See [docs/api.md](docs/api.md) for routes, fields, and error codes. See [docs/architecture.md](docs/architecture.md) for the chapter pipeline, memory layers, and workspace layout.

## Tests

```bash
pytest -m "not slow"
pytest -m slow
```

The first command skips tests that load the real embedding model. The second command runs only those tests.

## Documentation

- [中文文档](docs/readme-zh.md)
- [Backend API](docs/api.md)
- [Architecture](docs/architecture.md)

## License

This project is licensed under the [MIT License](LICENSE). Third-party services and models (such as the DeepSeek API and local embedding models) are governed by their own terms.
