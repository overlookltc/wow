# 后端 API 接口文档

本文描述 `ai_novel.api.server:app` 暴露的 HTTP 接口。实现位于 `src/ai_novel/api/`。

启动服务：

```bash
ai-novel serve
```

默认监听 `127.0.0.1:8001`。可用 `--host` 和 `--port` 改绑定地址。FastAPI 自带交互文档在 `/docs`，OpenAPI 描述在 `/openapi.json`。

工作区由环境变量 `AI_NOVEL_WORKSPACE` 决定，默认是进程当前目录下的 `workspace`。

## 约定

成功响应使用同一信封，`/health` 除外：

```json
{
  "code": 0,
  "data": {},
  "message": "success"
}
```

`code` 在成功时为 `0`。失败时 FastAPI 返回 HTTP 错误，正文是 `{"detail": "..."}`。

路径参数里的 `project_id` 和 `user_id` 必须是单段名字，并通过 `validate_path_segment` 校验：拒绝空串、`.`、`..`、`/`、`\`、NUL（`\0`）以及 UTF-8 编码字节长度超过 128 的名字。非法名字返回 400（超长 `project_id` 不会触发 500）。

项目标识严格执行方案 A：`manifest.project_id == dir.name`（`project_id == dir.name`）。项目目录必须直接以 `project_id` 命名，且 `manifest.json` 中的 `project_id` 必须与目录名一致。目录名与 `manifest.project_id` 不一致、项目目录或 `manifest.json` 是符号链接、`manifest.json` 损坏/不是合法 JSON 对象、或缺少 `project_id` 的项目目录一律视为非法项目目录：列表与调度发现会跳过并记录日志；按项目名解析的接口返回 500，`detail` 为 `Invalid project manifest`。项目目录或 `manifest.json` 不存在时返回 404。没有 manifest 的普通目录不视为项目。

CORS 只接受 `http` 或 `https` 的 `localhost` 与 `127.0.0.1`，可带端口。`allow_credentials` 为 false。

## 鉴权

读者写操作和部分读操作要求请求头 `X-User-Token`。服务端先把库里的 `api_token` 和请求头值编码为 UTF-8 bytes，再用 `secrets.compare_digest` 做恒定时间比较（不依赖字符长度分支）。缺 token、token 为空、内容不同或非 ASCII token 都返回 401，`detail` 为 `Invalid user token`。用户不存在返回 404。

`POST /api/users` 会在响应里返回 `api_token`。`GET /api/users/{user_id}` 不返回 token。旧用户若库里 token 为空，本机执行 `ai-novel user get <user_id>` 会补发并打印 token。

需要 `X-User-Token` 的接口：

- `POST /api/users/{user_id}/progress`
- `GET /api/users/{user_id}/progress/{project_id}`
- `GET /api/users/{user_id}/interactions`
- `POST /api/choices/{choice_id}/vote`
- `POST /api/polls/{poll_id}/vote`

其余接口不校验读者身份。

## 健康检查

### `GET /health`

无需鉴权。

```json
{"status": "ok"}
```

## 小说

### `GET /api/novels`

列出工作区里带合法 `manifest.json` 的项目。目录名与 `manifest.project_id` 不一致、符号链接目录/符号链接 manifest、以及损坏的 manifest 都会被跳过并写日志。

`data.novels[]` 字段：

| 字段 | 含义 |
| --- | --- |
| `project_id` | 项目目录名（等于 `manifest.project_id`） |
| `title` | 书名 |
| `synopsis` | 简介 |
| `tags` | 标签列表 |
| `season` | 季名 |
| `update_schedule` | 更新说明 |
| `status` | `init`、`serializing`、`suspended`、`completed` |
| `total_chapters` | `progress.current_chapter` |
| `total_words` | `progress.total_published_words` |
| `created_at` | ISO 时间，可能为 null |

### `GET /api/novels/{project_id}/profile`

返回单本小说概况。方案 A 下 `data.novel_id` 等于 `project_id`，也等于项目目录名和 `manifest.project_id`。其余字段与列表项相同，不含 `created_at`。

项目目录或 manifest 不存在时返回 404；损坏或非法的 manifest（包括目录名与 `manifest.project_id` 不一致或符号链接）返回 500，`detail` 为 `Invalid project manifest`。

## 章节

章节正文来自 `workspace/{project_id}/chapters/CH_XXX.md`。文件开头可以有 YAML frontmatter。

只读取 `chapters/` 目录中的普通文件 `CH_<数字>.md`（例如 `CH_001.md`）。`chapters/` 目录或章节文件为符号链接时会被忽略（单章接口返回 404），不会读取工作区外内容；非数字编号文件（如 `CH_extra.md`）会被忽略，不生成合成序号。所有章节接口都按 `manifest.progress.current_chapter` 门控，只暴露 `seq <= current_chapter` 的已发布章节。列表按 `(seq, 文件名)` 确定性排序。

`word_count` 先读 frontmatter。值不是整数时当作 0，再退回正文长度。

列表项不含 `body`。单章和最新一章含 `body`。读取文件时的 `OSError`/`UnicodeDecodeError` 会安全转换为 404 或 500，不返回未处理异常。

### `GET /api/novels/{project_id}/chapters`

返回 `data.chapters[]`：

| 字段 | 含义 |
| --- | --- |
| `chapter_id` | 文件名去掉 `.md`，例如 `CH_001`（列表与单章语义一致） |
| `seq` | 从文件名解析的序号 |
| `title` | frontmatter 的 `title`，缺省为 `第 {seq} 章` |
| `word_count` | 字数 |
| `published_at` | 发布时间字符串 |

没有 `chapters` 目录时返回空数组。

### `GET /api/novels/{project_id}/chapters/latest`

返回序号最大的一章，含 `body`。没有章节时返回 404，`detail` 为 `No chapters found`。

### `GET /api/novels/{project_id}/chapters/{chapter_seq}`

按序号读一章，含 `body`。找不到时返回 404，`detail` 为 `Chapter not found`。

单章 `data` 字段：`chapter_id`、`seq`、`title`、`word_count`、`published_at`、`body`。

## 剧情抉择

### `GET /api/novels/{project_id}/choices/current`

返回仍为 `active` 且 `deadline` 未过的最后一条抉择。没有则 `data` 为 null。

`data` 含 `choice_id`、`chapter_seq`、`chapter_title`、`question`、`description`、`deadline`、`total_votes`、`options[]`。选项含 `option_id`、`label`、`title`、`description`、`hint`、`vote_count`、`percent`。

### `GET /api/novels/{project_id}/choices/resolved`

返回最近一条 `resolved` 抉择。没有则 `data` 为 null。含胜出选项 `winner` 和各选项得票。`resolved_at` 使用该抉择的 `created_at`。

### `POST /api/choices/{choice_id}/vote`

需要 `X-User-Token`。请求体：

```json
{
  "user_id": "u_ab12cd34",
  "option_id": "opt_a"
}
```

`choice_id` 通过工作区 `.interact_index.json` 找到所属项目。找不到抉择返回 404。重复投同一选项幂等返回 200（不增加票数）；改投其他选项覆盖原票并返回 200（总票数仍为 1）。抉择已关闭或选项不存在返回 400。

成功时 `data` 为 `{"choice_id": "...", "total_votes": 1}`。投票成功后会尝试写入该用户的互动记录。记录失败只打日志，不撤销投票。

## 角色投票

### `GET /api/novels/{project_id}/polls/current`

返回最后一条 `active` 投票。没有则 `data` 为 null。含 `poll_id`、`week_label`、`question`、`description`、`total_votes`、`candidates[]`。候选人含 `candidate_id`、`name`、`role`、`quote`、`avatar_gradient`、`vote_count`、`percent`。

### `GET /api/novels/{project_id}/polls/recent`

返回最近 3 条 `closed` 投票，按关闭时间倒序。每条含各候选人得票比例和是否胜出。

### `POST /api/polls/{poll_id}/vote`

需要 `X-User-Token`。请求体：

```json
{
  "user_id": "u_ab12cd34",
  "candidate_id": "c1"
}
```

找不到投票返回 404。重复投同一候选人幂等返回 200（不增加票数）；改投其他候选人覆盖原票并返回 200（总票数仍为 1）。投票已关闭或候选人不存在返回 400。成功时 `data` 为 `{"poll_id": "...", "total_votes": 1}`。

### `GET /api/novels/{project_id}/heat-ranking`

汇总该小说全部角色投票。`data.ranking[]` 含 `candidate_id`、`name`、`role`、`avatar_gradient`、`total_votes`、`weeks_won`。至少有两轮投票时，每项还有 `trend`，值为 `up`、`down` 或 `stable`。

### `GET /api/battle-ranking`

跨小说比较。每本有进行中投票的小说取出当前票数前三的角色。

每本小说要求目录、`manifest.json`、`novel.db` 均非符号链接且为普通文件/有效项目。单个项目的 `novel.db` 损坏（`sqlite3.DatabaseError`）时记录日志并跳过该项目，不影响其他小说，接口仍返回 200。

`data.raw_ranking` 按票数排序。`data.normalized_ranking` 按 `votes / readers * 100` 排序，并带 `score`。读者数来自 `platform.db` 的 `reading_progress`。工作区不存在时两个列表都为空。

## 统计

### `GET /api/novels/{project_id}/stats`

`data` 字段：

| 字段 | 含义 |
| --- | --- |
| `total_chapters` | manifest 进度章数 |
| `total_words` | manifest 进度字数 |
| `total_readers` | 对该项目有阅读进度的用户数 |
| `total_interactions` | 剧情抉择条数加角色投票条数 |
| `total_votes` | 上述互动的总票数 |

没有 manifest 时返回 404。

## 读者

### `POST /api/users`

创建读者。无需请求体。`user_id` 形如 `u_` 加 8 位十六进制。

```json
{
  "code": 0,
  "data": {
    "user_id": "u_ab12cd34",
    "nickname": "一个安静的读者",
    "api_token": "0123456789abcdef0123456789abcdef"
  },
  "message": "success"
}
```

客户端应保存 `api_token`，后续写请求放到 `X-User-Token`。

### `GET /api/users/{user_id}`

返回 `user_id`、`nickname`、`joined_at`。不返回 `api_token`。用户不存在返回 404。

### `POST /api/users/{user_id}/progress`

需要 `X-User-Token`。请求体：

```json
{
  "project_id": "my_novel",
  "chapter_seq": 3,
  "chapter_title": "第三章",
  "percent": 40
}
```

`chapter_seq` 范围 0 到 1_000_000，`percent` 范围 0 到 100，超出范围返回 422。若工作区中存在该项目且 manifest 合法，`chapter_seq` 超过 `manifest.progress.current_chapter`（已发布章节）时返回 400。manifest 损坏或非法返回 500（`Invalid project manifest`）。项目目录不存在时保持兼容路径保存进度。成功时 `data` 为 null。

### `GET /api/users/{user_id}/progress/{project_id}`

需要 `X-User-Token`。有记录时 `data` 含 `current_chapter_seq`、`current_chapter_title`、`percent`、`last_read_at`。没有记录时 `data` 为 null。

### `GET /api/users/{user_id}/interactions`

需要 `X-User-Token`。`data` 为数组，每项含 `type`、`project_id`、`chapter_seq`、`status`、`created_at`。`type` 为 `plot_choice` 或 `character_vote`。

## 错误码

| HTTP | 何时出现 |
| --- | --- |
| 400 | 路径段非法（含空串、`.`、`..`、`/`、`\`、NUL、UTF-8 超过 128 字节），或投票、进度等业务校验失败（含超过已发布章节） |
| 401 | `X-User-Token` 缺失、不匹配或非 ASCII |
| 404 | 小说、章节、用户、抉择或投票不存在 |
| 422 | 请求体字段类型或范围不符合模型（含 `chapter_seq` 超出 0..1_000_000） |
| 500 | 项目 manifest 损坏、`manifest.project_id` 与目录名不一致、符号链接项目目录/manifest 等非法项目目录 |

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
