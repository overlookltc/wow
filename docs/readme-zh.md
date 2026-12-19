# AI Novel 中文说明

这是一套在本地工作区自动连载小说的系统。你用命令行创建项目、确认开书、生成章节。读者通过 HTTP 接口阅读、投票和记录进度。

英文说明在仓库根目录的 [README.md](../README.md)。接口细节见 [后端 API 接口文档](api.md)。模块关系见 [系统架构文档](architecture.md)。

## 环境要求

- Python 3.11 或更高
- 可访问 DeepSeek API 的密钥，用于真实生成
- 首次跑 L3 检索或 slow 测试时，需要能加载本地 embedding 模型

## 安装

在仓库根目录执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

编辑 `.env`，填入 `DEEPSEEK_API_KEY`。不要把 `.env` 提交进 git。

没有密钥时，生成命令会拒绝写正文。只有设置 `AI_NOVEL_FAKE_LLM=1` 才会走演示假模型，输出不是真实章节。

## 配置

| 变量 | 作用 |
| --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek 密钥。生成章节时必填 |
| `DEEPSEEK_MODEL` | 模型名。缺省 `deepseek-flash` |
| `AI_NOVEL_WORKSPACE` | 工作区路径。缺省 `workspace` |
| `EMBEDDING_LOCAL_MODEL` | 本地 embedding 模型。缺省 `BAAI/bge-small-zh-v1.5` |
| `AI_NOVEL_FAKE_LLM` | 设为 `1` 时启用演示假模型 |

选定 embedding 模型后再开始写章。换成维度不同的模型后，旧项目的 L3 索引会对不上。

## 开一本小说

```bash
ai-novel init 雨夜便利店的店员发现监控里多了一个人
```

命令会在工作区创建项目目录，并写出 `project_proposal.md`。先读提案，再确认开书：

```bash
ai-novel confirm <project_id> --window 20:00-23:00 --max-chapters 1
```

`--window` 使用 `HH:MM-HH:MM`。传入 `none` 表示不限制时间窗。时间窗和其他连载项目重叠时，命令会列出冲突。确认覆盖时加上 `--force`。

不带项目名时，`init`、`confirm`、`config`、`continue`、`delete` 会进入交互选择。

## 生成章节

手动写下一章：

```bash
ai-novel continue <project_id>
```

指定章号时，章号必须等于当前进度加一：

```bash
ai-novel run <project_id> 2
```

按调度跑一轮：

```bash
ai-novel run-cycle
```

`schedule` 与 `run-cycle` 相同。一轮最多生成一章。没有项目落在当前时间窗时，命令打印空闲并退出。manifest 损坏时，命令打印错误并以 1 退出。

查看各项目状态：

```bash
ai-novel status
```

manifest 损坏时，命令打印错误并以 1 退出。

未确认的项目不能生成。达到当日章数上限后，`continue` 和 `run` 会停止。质量闸门连续失败后，项目变为 `suspended`，需要再次 `continue`。

## 维护、配置和删除

改时间窗、每日章数或书名：

```bash
ai-novel config <project_id> --window 21:00-01:00 --max-chapters 2 --title 新书名
```

只维护一本：

```bash
ai-novel maintain <project_id>
```

维护全部项目：

```bash
ai-novel maintain --all
```

删除项目会去掉项目目录，并清理 `platform.db` 和互动索引里的引用。不加 `--force` 时，必须输入 `DELETE` 才执行。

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

创建读者后保存返回的 `api_token`。写进度和投票时带上请求头 `X-User-Token`。用户查询接口不返回 token。旧账号可在本机执行：

```bash
ai-novel user get <user_id>
```

完整路径、字段和错误码见 [后端 API 接口文档](api.md)。

## 读者互动命令

```bash
ai-novel interact choices <project_id>
ai-novel interact vote <user_id> <choice_id> <option_id>
ai-novel interact close <choice_id>
ai-novel interact polls <project_id>
ai-novel interact poll create <project_id>
ai-novel interact heat <project_id>
```

CLI 投票不走 HTTP token。HTTP 投票必须带 `X-User-Token`。

## 测试

```bash
pytest -m "not slow"
pytest -m slow
```

第一条跳过加载真实 embedding 模型的测试。第二条只跑这些慢测试。

## 工作区里有什么

确认开书后，一本书的目录大致如下：

- `manifest.json` 保存状态、进度和日程
- `chapters/` 保存已发布正文
- `l1_buffer/`、`l2_nusg/`、`l3_rag_index/` 保存三层记忆
- `novel.db` 保存该小说的投票和发布队列

工作区根目录还有 `platform.db`、`scheduler_config.json` 和调度锁。这些运行时文件默认被 git 忽略。

## 开源协议

本项目基于 [MIT 协议](../LICENSE)开源。DeepSeek API 与本地 embedding 模型等第三方服务或资产遵循其各自的使用条款。
