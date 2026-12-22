# 后端 API 接口文档

本文描述 `ai_novel.api.server:app` 暴露的无状态 HTTP 接口。实现位于 `src/ai_novel/api/`，数据全部存储在 PostgreSQL 16 + `pgvector` 中。

启动服务：

```bash
ai-novel serve
```

服务默认监听 `127.0.0.1:8001`，通过环境变量 `DATABASE_URL` 连接 PostgreSQL（可选配置 `DB_POOL_MIN_SIZE`、`DB_POOL_MAX_SIZE`）。FastAPI 交互文档位于 `/docs`，OpenAPI 描述位于 `/openapi.json`。

## 约定

除 `/health` 外，成功响应使用统一信封：

```json
{
  "code": 0,
  "data": {},
  "message": "success"
}
```

失败时返回 FastAPI HTTP 错误 JSON：`{"detail": "..."}`。

路径参数和请求体中的 `project_id`、`user_id` 必须通过 `validate_path_segment` 校验：拒绝空串、`.`、`..`、`/`、`\`、NUL（`\0`）以及 UTF-8 编码超过 128 字节的名称。非法标识返回 `400`。

CORS 默认只允许 `http` 或 `https` 的 `localhost` 与 `127.0.0.1`（可带端口），`allow_credentials` 为 `false`。

## 鉴权

需要用户身份的接口要求请求头 `X-User-Token`，且**先执行 `require_user()` 鉴权**，再解析项目或查询业务数据，防止未认证的资源探测。服务端将数据库中的 `api_token` 与请求头值编码为 UTF-8 字节后使用 `secrets.compare_digest` 恒定时间比对。

- 用户不存在返回 `404`。
- 缺 token、空 token、不匹配或非 ASCII token 返回 `401`（`detail: "Invalid user token"`）。
- `POST /api/users` 返回 `api_token`；`GET /api/users/{user_id}` 不返回 token。
- 旧用户若库里 `api_token` 为空，在本机执行 `ai-novel user get <user_id>` 会自动补发并打印新 token。

需要 `X-User-Token` 的接口：

- `POST /api/users/{user_id}/progress`
- `GET /api/users/{user_id}/progress/{project_id}`
- `GET /api/users/{user_id}/interactions`
- `POST /api/choices/{choice_id}/vote`
- `POST /api/polls/{poll_id}/vote`

## 健康检查

### `GET /health`

无需鉴权，返回 `{"status": "ok"}`。

## 小说

### `GET /api/novels`

从 `projects` 表列出全部项目。`data.novels[]` 字段：

| 字段 | 含义 |
| --- | --- |
| `project_id` | 项目唯一标识 |
| `title` | 书名 |
| `synopsis` | 简介 |
| `tags` | 标签列表 |
| `season` | 季名 |
| `update_schedule` | 更新说明 |
| `status` | `init`、`serializing`、`suspended`、`completed` |
| `total_chapters` | `progress.current_chapter` |
| `total_words` | `progress.total_published_words`，已发布章节的英文单词总数 |
| `created_at` | UTC ISO 8601 时间戳 |

### `GET /api/novels/{project_id}/profile`

返回单本小说概况，`data.novel_id` 等于 `project_id`。其余字段与列表项相同（不含 `created_at`）。项目不存在返回 `404`。

## 章节

章节正文直接读取 PostgreSQL `chapters` 表（CLI 可通过 `ai-novel export <project_id> --out <dir>` 按需导出 Markdown）。所有读者侧章节接口只暴露 `status = 'published'` 且 `seq <= projects.progress.current_chapter` 的章节，并按 `seq` 升序排列。

### `GET /api/novels/{project_id}/chapters`

返回 `data.chapters[]`（不含正文 `body`）：

| 字段 | 含义 |
| --- | --- |
| `chapter_id` | 例如 `CH_001` |
| `seq` | 章节序号（正整数） |
| `title` | 章节标题 |
| `word_count` | 英文单词数 |
| `published_at` | UTC ISO 8601 时间戳 |

项目不存在返回 `404`；项目存在但无已发布章节时返回空数组。

### `GET /api/novels/{project_id}/chapters/latest`

返回序号最大的一章（含 `body`）。项目不存在返回 `404`；无已发布章节返回 `404`（`detail: "No chapters found"`）。

### `GET /api/novels/{project_id}/chapters/{chapter_seq}`

按序号读取单章（含 `body`）。未找到或未发布返回 `404`（`detail: "Chapter not found"`）。

## 剧情抉择

### `GET /api/novels/{project_id}/choices/current`

返回 `status = 'active'` 且 `deadline > now()`（精确边界：`deadline <= now()` 视为已截止）的最新一条抉择。无有效抉择时 `data` 为 `null`。

### `GET /api/novels/{project_id}/choices/resolved`

返回最新一条 `status = 'resolved'` 的抉择，包含胜出选项 `winner` 与各选项得票比例。无记录时 `data` 为 `null`。

### `POST /api/choices/{choice_id}/vote`

需要 `X-User-Token`。请求体：

```json
{
  "user_id": "u_ab12cd34",
  "option_id": "opt_a"
}
```

服务端在单一 PostgreSQL 事务内完成票数写入与重算。重复投同一选项幂等返回 `200`；改投其他选项覆盖原票并返回 `200`。抉择不存在返回 `404`；已截止/已关闭或选项不存在返回 `400`。成功返回 `{"choice_id": "...", "total_votes": 1}`，并尝试记录一条 `user_interactions`（记录失败仅打日志，不回滚投票）。

## 角色投票

### `GET /api/novels/{project_id}/polls/current`

返回当前 `status = 'active'` 的投票。无记录时 `data` 为 `null`。

### `GET /api/novels/{project_id}/polls/recent`

返回最近 3 条 `status = 'closed'` 的投票，按关闭时间倒序排列。

### `POST /api/polls/{poll_id}/vote`

需要 `X-User-Token`。请求体：

```json
{
  "user_id": "u_ab12cd34",
  "candidate_id": "c1"
}
```

单一事务写入并重算得票。投票不存在返回 `404`；已关闭或候选人不存在返回 `400`。成功返回 `{"poll_id": "...", "total_votes": 1}`。

### `GET /api/novels/{project_id}/heat-ranking`

汇总该小说全部角色投票，返回 `data.ranking[]`（含 `candidate_id`、`name`、`role`、`avatar_gradient`、`total_votes`、`weeks_won`；至少两轮投票时附加 `trend`）。

### `GET /api/battle-ranking`

跨小说比较。从每本存在进行中投票的小说取票数前三的角色，返回 `raw_ranking`（按票数）和 `normalized_ranking`（按 `votes / readers * 100`）。只读查询，不打开写事务。

## 统计

### `GET /api/novels/{project_id}/stats`

返回 `total_chapters`、`total_words`、`total_readers`、`total_interactions`、`total_votes`。只读查询，不打开写事务。项目不存在返回 `404`。

## 读者

### `POST /api/users`

创建读者账号，无需请求体。返回 `user_id`（`u_` + 8 位十六进制）、`nickname` 与 `api_token`。

### `GET /api/users/{user_id}`

返回 `user_id`、`nickname`、`joined_at`。不返回 `api_token`。用户不存在返回 `404`。

### `POST /api/users/{user_id}/progress`

需要 `X-User-Token`。请求体：

```json
{
  "project_id": "my_novel",
  "chapter_seq": 3,
  "chapter_title": "Returns",
  "percent": 40
}
```

- `chapter_seq` 范围为 `0` 到 `1_000_000`，`percent` 范围为 `0` 到 `100`，越界返回 `422`。
- `chapter_title` 含 NUL 字符（`\u0000`）时返回 `422`。
- 若项目存在于 `projects` 表且 `chapter_seq > progress.current_chapter`，返回 `400`（`exceeds published chapters`）。
- 成功时 `data` 为 `null`。

### `GET /api/users/{user_id}/progress/{project_id}`

需要 `X-User-Token`。有记录时返回 `current_chapter_seq`、`current_chapter_title`、`percent`、`last_read_at`；无记录时 `data` 为 `null`。

### `GET /api/users/{user_id}/interactions`

需要 `X-User-Token`。返回数组，每项含 `type`（`plot_choice` 或 `character_vote`）、`project_id`、`chapter_seq`、`status`、`created_at`。

## 错误码

| HTTP | 说明 |
| --- | --- |
| `400` | 非法路径段/标识（超过 128 UTF-8 字节或含非法字符），或业务校验失败（投票已截止、进度超过已发布章节） |
| `401` | `X-User-Token` 缺失、不匹配或非 ASCII |
| `404` | 小说、章节、用户、抉择或投票不存在 |
| `422` | 请求体字段类型或数值范围不合法（含 `chapter_seq` 越界） |
| `500` | 服务端数据库异常 |

## 调用示例

```bash
curl -s http://127.0.0.1:8001/health

curl -s -X POST http://127.0.0.1:8001/api/users

curl -s http://127.0.0.1:8001/api/novels

curl -s -X POST http://127.0.0.1:8001/api/users/u_ab12cd34/progress \
  -H 'Content-Type: application/json' \
  -H 'X-User-Token: YOUR_TOKEN' \
  -d '{"project_id":"my_novel","chapter_seq":1,"percent":10}'
```
