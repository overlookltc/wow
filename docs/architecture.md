# 系统架构文档

本系统在本地工作区里自动连载小说。操作者用 CLI 初始化、确认和生成章节。读者用 HTTP API 读章节、投票和记录进度。生成依赖 DeepSeek 的 OpenAI 兼容接口。向量检索只用本地 embedding 模型。

代码包名是 `ai_novel`，源码在 `src/ai_novel/`。命令行入口是 `ai-novel`。

## 运行时组成

```
操作者 CLI                 读者客户端
    |                          |
    v                          v
ai_novel.cli            FastAPI 应用
    |                          |
    +-------- NovelOrchestrator
    |                |
    |     +----------+-----------+
    |     |          |           |
    |  章节工厂    调度器      互动服务
    |     |          |           |
    |  L1/L2/L3    队列锁     novel.db
    |     |                      |
    +-----+----------------------+
                  |
            工作区文件和 SQLite
```

CLI 和 HTTP 服务读同一个工作区。默认路径是 `workspace/`，可用 `AI_NOVEL_WORKSPACE` 改掉。

`NovelOrchestrator` 负责项目生命周期、单章生成、提交和质量熔断。`TimeSlottedScheduler` 负责时间窗、每日章数上限、冷却和 `.scheduler.lock`。HTTP 层不生成章节，只读已发布文件和互动数据。

## 项目生命周期

1. `ai-novel init` 调用初始化阶段。四个核心步骤依次写出类型、世界观、叙事结构和角色心理。任一步 JSON 无法解析就中止，并删除本次新建的项目目录。
2. 初始化写入 L2 模块、提案 `project_proposal.md` 和 `manifest.json`。此时 `status` 为 `init`。
3. `ai-novel confirm` 把状态改为 `serializing`，并写入时间窗和每日章数上限。未确认的项目不能生成章节。
4. `run-cycle`、`continue` 或 `run` 生成下一章。通过质量闸门后写入 `chapters/CH_XXX.md` 并更新进度。
5. 连续失败达到上限后，项目变为 `suspended`。操作者可以再次 `continue`。

`project_id` 来自初始化方向字符串，只保留字母、数字、下划线和中文，最长 40。

## 章节工厂

单章由图 `factory/chapter_factory.py` 驱动，节点顺序固定：

| 节点 | 职责 |
| --- | --- |
| N4 | 叙事设计 |
| N5 | 情节节拍 |
| N3 | 角色审计。否决时在预算内回到 N5 |
| N6 | 对话 |
| N7 | 润色正文 |
| N8 | 内部试读。`Revise` 时回到 N5，`Reject` 时结束本次尝试；`Pass` 但分数低于 `QA_Thresholds` 时在预算内回到 N5 |
| N9 | 外部评论。`Revise` 时回到 N5，`Reject` 时结束本次尝试；`Pass` 但至少 3 个维度低于 6 时直接结束本次尝试，不再调用 N10 |
| N10 | 封面与视觉说明 |

一次尝试里，N3 否决、N8/N9 的 `Revise` 以及 N8 `Pass` 但低于 `QA_Thresholds` 的回退共用最多 2 次回环（回环上限为 2）。编排器对同一章最多跑 3 次完整尝试（单章最大尝试次数为 3）。

质量闸门 `evaluate_attempt` 在这些情况下判定失败：

- N3 否决
- N7 正文为空
- N8 不是 `Pass`，或 N8 得分低于 L2 `QA_Thresholds`（`QA_Thresholds` 校验 N8 得分）
- N9 不是 `Pass`，或 N9 至少有 3 个维度低于 6（N9 校验 `< 6` 维度数 `≥ 3`）
- 任一节点走了回退结果

初始化写入的阈值是 `logic_consistency_min` 7、`plot_progression_min` 7、`pacing_hook_min` 6、`information_density_min` 6、`thematic_alignment_min` 6。

## 记忆分层

每本小说目录内有三层记忆。

L1 在 `l1_buffer/`。保存最近节拍、事件、正文和章节摘要，供下一章组装上下文。

L2 在 `l2_nusg/`。每个模块一个 JSON，使用 AMS 信封，业务字段在 `payload`。初始化会建立这些模块：

- `World_Codex`
- `Genre_Engine`
- `Psycho_Matrix`
- `Story_Graph`
- `Voice_Fingerprints`
- `Prose_Style_Guide`
- `QA_Thresholds`
- `Thematic_Anchor`
- `Visual_DNA`
- `Character_Graph`
- `Timeline_Engine`
- `POV_Registry`

线性增长的 L2 数组超过热窗口后，旧条目进入 `l2_nusg/archive/`。归档 JSON 用临时文件加替换写入。

L3 在 `l3_rag_index/`。`documents.json` 保存文档，向量索引使用 FAISS。默认 embedding 模型是 `BAAI/bge-small-zh-v1.5`，维度 512。换一个维度不同的模型后，已有项目的索引对不上。当前没有重建命令。

检查点在 `l2_checkpoint/`。提交前 `CommitGuard` 备份记忆目录。L3 写入失败时回滚该章提交。

JSON 状态文件走 `atomic_write_json`。先写同目录临时文件，再 `os.replace` 到目标路径。

## 调度

`scheduler_config.json` 放在工作区根目录；缺失时只读命令使用内存缺省值且不落盘，确认/配置/调度等写入路径会保存默认文件。缺省值：

| 键 | 缺省 |
| --- | --- |
| `cooldown_minutes` | 5 |
| `timezone` | `America/Los_Angeles` |
| `lock_timeout_minutes` | 30 |
| `default_window_hours` | 4 |

`run-cycle` 先抢 `.scheduler.lock`，再检查是否存在无法解析的 `manifest.json`。有损坏 manifest 时返回 `status=error`，CLI 以 1 退出。`status` 发现损坏 manifest 时也打印错误并以 1 退出。列表类命令仍会跳过损坏项目。

通过检查后，调度器挑选当前时间窗内、未达每日上限、且不在冷却中的 `serializing` 项目，生成一章。`continue` 和 `run` 也要拿到同一把锁，并遵守每日上限。`run` 还要求传入的章号等于当前进度加一。

每本小说自己的 `novel.db` 里有 `publishing_queue`，记录今日已写章数、上次运行时间和计划时间。

## 存储布局

```
workspace/
  platform.db
  scheduler_config.json
  .scheduler.lock
  .interact_index.json
  {project_id}/
    manifest.json
    project_proposal.md
    novel.db
    chapters/CH_001.md
    l1_buffer/
    l2_nusg/
    l2_nusg/archive/
    l3_rag_index/
    l2_checkpoint/
```

`platform.db` 保存读者、阅读进度、订阅、反馈，以及跨项目的投票记录。`novel.db` 保存该小说的剧情抉择、角色投票、发布队列和检查点。`.interact_index.json` 把 `choice_id` 和 `poll_id` 映射到项目。

这些运行时文件默认不进 git。

## HTTP 边界

FastAPI 应用在 `src/ai_novel/api/server.py`。路由按小说、章节、抉择、投票、读者、统计拆分。项目路径经过 `safe_join`，解析后必须仍在工作区根下。

读者身份靠创建用户时发的 `api_token`。服务端不把 token 放进用户查询接口。细节见 [后端 API 接口文档](api.md)。

服务默认只绑本机。CORS 也只放行本机来源。

## LLM 与演示模式

CLI 启动时读取仓库根目录 `.env`。有 `DEEPSEEK_API_KEY` 时，客户端指向 `https://api.deepseek.com`，默认模型 `deepseek-flash`。

没有密钥时，生成命令失败。只有显式设置 `AI_NOVEL_FAKE_LLM=1` 才使用返回 `{}` 的假模型，输出不能当正文。

`status`、`serve` 这类不调用模型的命令在没有密钥时仍可运行。

## 源码分区

| 路径 | 内容 |
| --- | --- |
| `src/ai_novel/cli.py` | 命令行入口 |
| `src/ai_novel/orchestrator/` | 编排、初始化、调度 |
| `src/ai_novel/factory/` | 单章 LangGraph |
| `src/ai_novel/agents/` | 各节点提示词与解析 |
| `src/ai_novel/memory/` | L1、L2、L3、检查点、提交保护 |
| `src/ai_novel/interact/` | 剧情抉择和角色投票 |
| `src/ai_novel/user/` | 读者资料与进度 |
| `src/ai_novel/db/` | SQLite 连接和表结构 |
| `src/ai_novel/api/` | HTTP 服务 |

测试在 `tests/`。`tests/conftest.py` 把工作区和密钥隔到临时目录。标记为 `slow` 的测试会加载真实本地 embedding 模型。
