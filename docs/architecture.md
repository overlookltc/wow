# 系统架构文档

本系统基于 **PostgreSQL 16 + `pgvector`** 实现无状态自动连载小说平台。操作者通过 CLI 初始化、确认、生成、维护与导出章节。读者通过 HTTP API 阅读章节、参与互动投票并保存阅读进度。正文生成依赖 DeepSeek 的 OpenAI 兼容接口；L3 语义检索使用本地 embedding 模型与 `pgvector`。

代码包名是 `ai_novel`，源码位于 `src/ai_novel/`，命令行入口是 `ai-novel`。

## 运行时组成

```text
操作者 CLI                       读者客户端
    |                                |
    v                                v
ai_novel.cli                    FastAPI 应用
    |                                |
    +--------- NovelOrchestrator ----+
    |                 |
    |    +------------+------------+
    |    |            |            |
    |  章节工厂     调度器       互动与读者服务
    |    |            |            |
    +----+------------+------------+
                      |
             PGPool (psycopg_pool)
                      |
          PostgreSQL 16 + pgvector
```

CLI 和 HTTP 服务均无本地业务文件状态，统一连接 `DATABASE_URL` 指向的 PostgreSQL 数据库。

- `NovelOrchestrator` 负责项目初始化、单章生成、单事务 `final_commit` 和质量熔断。
- `TimeSlottedScheduler` 负责时间窗调度、每日章数上限、冷却时间，并使用 `FOR UPDATE SKIP LOCKED` 与会话级 `pg_try_advisory_lock` 保障多 Worker 并发安全。
- HTTP 服务在 FastAPI `lifespan` 中初始化与关闭 `PGPool`，只读取/写入读者交互与已发布数据，不触发章节生成。

## 项目生命周期

1. `ai-novel init` 在内存暂存视图 `_StagingL2Store` 中依次完成 4 步初始化 LLM 调用（类型、世界观、叙事结构、角色心理）。任一步 JSON 无法解析即抛出 `InitPhaseError`，数据库零写入。
2. 4 步全部成功后，`InitPhaseRunner.persist()` 在单一 PG 事务内原子写入 `projects` 行、13 个默认 `l2_documents` 行和初始 `l1_buffers` 行。初始状态为 `init`。
3. `ai-novel confirm` 在项目级 advisory lock 下将状态改为 `serializing`，并写入时间窗、每日章数上限与 `publishing_queue` 调度行。未确认项目不能生成章节。
4. `run-cycle`、`continue` 或 `run` 生成下一章。通过质量门控后，`final_commit` 在单一 PG 事务中原子写入 `chapters`、更新 `projects.progress` / `quality_gate`、推进 L1/L2/L3、写入检查点并更新 `publishing_queue`。任一步失败整个事务回滚，零残留。
5. 连续 3 次尝试失败后项目转为 `suspended` 并记录失败详情，操作者修复后可再次 `continue`。

`project_id` 默认由故事方向的开头推导，也可用 `ai-novel init --id` 指定。两种写法都整理成小写英文、数字、下划线和连字符，最多 40 个字符，不截断单词；没有英文字母或数字时用 `untitled_` 加固定编号。已有项目的 ID 不变。之后经过 `validate_path_segment` 校验（拒绝空串、`.`、`..`、斜杠、NUL 与 UTF-8 超过 128 字节的字符串）。

## 章节工厂

单章生成由 `src/ai_novel/factory/chapter_factory.py` 的 LangGraph 状态机驱动，节点顺序固定：

| 节点 | 职责 |
| --- | --- |
| N4 | 叙事设计（读取 `reader_context` 中的上章抉择结果与角色热度） |
| N5 | 情节节拍 |
| N3 | 角色审计（否决时在预算内退回 N5） |
| N6 | 对话生成 |
| N7 | 正文润色与 `[SUMMARY_JSON]` 提取 |
| 自查 | 写手重读新初稿，只替换与事实、位置、时间矛盾的句子，以及最多 10 处与前几章重复的动作、措辞或过多的否定动作；失败时保留原稿。定点修改后的稿子跳过这一步 |
| 语言检查 | 程序检查正文与摘要里有没有中日韩文字，不调用模型。有就退回 N7 改一次（每稿一次，不占审稿的修改次数），改过的稿子重新自查；改后正文只剩 10 个不重复的字符以内则放行并记录警告，否则结束本次尝试。章节通过后、提交之前，再去掉章名、标题行、计划和摘要里仍不是英文的部分：缺了摘要就用剧情点补，读者抉择不完整就不发 |
| N8 | 内部试读（`Revise` 或低于 `QA_Thresholds` 时在预算内退回 N7 或 N5；`Reject` 结束本次尝试） |
| N9 | 外部评论（`Revise` 退回 N7 或 N5；`Reject` 结束本次尝试；`Pass` 但 `< 6` 维度数 `≥ 3` 时跳过 N10） |
| N10 | 封面与视觉说明 |

一次尝试内，N3 否决、N8/N9 `Revise` 与 N8 低于阈值的回退共用 `MAX_REVISE_LOOPS = 2`；如果只剩文字问题（`revision_scope` 为 `prose`），再多给 `EXTRA_PROSE_LOOPS = 1` 次修改与复审，通过标准不变。编排器对单章最多执行 `MAX_CHAPTER_ATTEMPTS = 3` 次完整尝试。

N6、N7、N8 通过 `chapter_brief` 获得 N4 决定的视角人物、叙事距离、倒叙安排与章末设计。退回重写时，N5 可看到上一版节拍表，N6、N7 可看到修改意见，N7 还可看到上一稿正文。

N8、N9 用 `revision_scope` 决定退回位置：`prose` 只退回 N7，在上一稿上修改被点名的段落；`plan` 或缺失时退回 N5 重排节拍。N5 在节拍表的 `exact_facts` 中只列出本章会用到、且写手看不到 `Story_Graph` 或 `earlier_chapters` 就会写错的内容（时间、在场人物、人名年龄数字、文书原话、物件位置与用法、物证，涉及未揭露真相的除外；用到世界核心机制时抄入 `earlier_chapters` 中说明它如何运作的原句以保持说法一致），避免重复节拍或抄入无关前文细节，每条简短、尽量不超过 25 条，得知途径也只在本章真有人说起时才写入；随身或使用的物件（含铺垫与破绽所附之物）须有来处，初次见面的人物不得未交代就知其姓名职业习惯，日期间隔须算准并写入 `exact_facts`；N6、N7 不得凭空编造距离、时长、数量或日期；N7 只在场景需要时把事实写进正文，自查与 N8 核对正文与 `exact_facts` 是否一致，不要求每条都出现；自查第 5 项先填写最多 6 项 `workings` 核对世界运作规则（不写入章节记录）；N8 打分前先填最多 15 项 `continuity_checks`（该字段不进 `revise_notes`，不传给写手），先逐字核对世界运作规则与 `World_Codex` / `earlier_chapters`（跳过 `lies` 中的 `tell`、`standing`），第 1 章只核对本章内部与 `World_Codex`，从第 2 章起对照 `earlier_chapters`，有来路不明或前后矛盾即把 `logic_consistency` 压到不超过 6。N8 复核无人交代却说出未知信息的情况，不合格时 `logic_consistency` 不超过 6。N4 在 `held_back` 中列出分卷计划留给后续章节的反转，并让这些答案保持在主角“够不着”的位置（不能放到主角手里再找借口不看）；N8 据此检查是否提前揭底，并在有人言行明显相反而主角没察觉时退回 N7 改文字（`prose`），在主角明明能看、能开、能问却不做时将 `logic_consistency` 压到不超过 6 分并退回重排计划（`plan`）。当主角得知与前文相关的新信息时（`clue` 除外，仍按谎言规则处理），N5 须查 `earlier_chapters` 并在节拍中写明前文内容、出处及主角的看法（不推导出未揭露真相或解决 `held_back`）；若新信息与前文矛盾而正文未写出主角想起旧事，N8 引出前后两段并退回 N7 改文字（`prose`）。前 3 章的 N4 与 N8 还会收到 `book_hook`（仅含 `Genre_Engine.logline`），保证第 1 章就抛出全书的核心悬念，只把答案留到后面。每一章的 N4 与 N8 都会收到 `genre_promise`（取自 `Genre_Engine` 的 `genre`、`sub_genre`、`reader_promise`、`pacing_notes` 非空字段，不含 `direction`）；N4 据此在 `promise_step` 中规划本章往前推进一步的类型期待，N5 为其安排至少一个完整节拍，N8 必须引出兑现该期待的段落，否则 `pacing_hook` 不超过 5 并退回重排计划。对爱情类（含浪漫奇幻及感情线主导）作品，N4、N5、N7、N8 要求写出让读者感受到的吸引与心动瞬间（仅有信任或合作不算），尺度服从 `pacing_notes`。N4 还要写明本章的 `goal`（主角主动追求的目标与阻力，多数场景由主角行动推动）与 `turn`（主角做了什么无法收回的事、为何犹豫、付出什么代价），并回应上一章结尾的压力，不重演最近两章的场景；`goal`、`turn`、`promise_step` 和 `clue_readings` 出自知道真相的角色，只交给 N5。N8 检查本章是否由主角主导、有没有实质变化、有没有重演前文：前两项不合格时 `plot_progression` 不超过 6，第三项不合格时 `pacing_hook` 不超过 5，都会退回修改。

**谎言账本**（`Story_Graph["lie_ledger"]`，`memory/lie_ledger.py`）：建书时由规划角色列出角色的谎言，记录说话人、说法、真相、动机、破绽和拆穿章节。程序会丢弃不公平的谎言（说出与拆穿之间没有破绽、先拆穿后说出、超出全书章数），每章最多新增 2 条，读者先起疑的最多占四分之一。每章的安排由程序按账本算出，漏写的顺延到下一章；说出、露破绽、拆穿必须依次发生在不同章节。破绽只写看得见、听得见的内容，在别的情节里顺带出现；读者要先知道某个日常事实才能看懂的破绽，另配一条铺垫（`setup`），铺垫没写到之前，破绽顺延；铺垫可能早于谎言出现，所以交给各节点时只有细节，不带它对应的谎言。破绽没人点破，但正文要让读者看到主角当时在留意别的事，不能写成“视而不见”；破绽避开全书最显眼的日期、数字或名称，也不落在主角自己的衣物、工具、身体或最熟悉的行当上；N4 尽量把容易引人联想的 `tell`、`setup`、`clue` 排在主角发现加害证据之前或远离之处。若与主角听过的话明显冲突，由 N4 在 `clue_readings` 中给出日常视角下的合理误解（或让主角看出矛盾并给出错误的日常理由、追问或决定核实，最多三句），经 N5 的节拍传给写手；N8 不得要求删减或淡化节拍安排的反应，且会收到自己对本章前几稿提过的 `earlier_notes`，同一处 `setup`/`clue` 最多要求淡化一次；其余与已知事实冲突的言行，主角必须有反应，或给出不追问的理由，由 N8 检查。说谎的内容由账本规定，措辞由 N6、N7 按人物口吻来写。策划与内部试读（N4、N5、N8）能看到真相；N3（其审核结果会传给 N6 和 N7）、N6、N7 与自查只知道哪句是假的，拆穿时才拿到真相，因此 N3 和 N6 不再读取 `Story_Graph`（对所有书生效）。N9 的意见也会传到写手手里，而且 `Story_Graph` 的伏笔、分卷大纲和收束方案同样写着谜底，所以 N9 不读取 `Story_Graph`、作者的原始构思（`direction`）和 N8 的报告，主题从 `Thematic_Anchor` 取得。建书时，世界设定角色将故事开场时还不为人知的秘密单独写入 `hidden_truths`，由程序从 `World_Codex` 中取出、仅交给规划角色参考（不落盘也不交给人物设定）；类型设定（`Genre_Engine`）则通过提示词要求不写反转或秘密。建书时的人物设定同样会传到写手手里，所以那一步不读取构思、`Story_Graph` 和账本，只读规划角色另写的 `cast_notes`：每个人的姓名、年龄、公开身份和众所周知的关系。程序只放行这四个字段，并补上漏掉的说谎者，再存入 `Story_Graph` 供策划与审稿核对。人物设定不知道剧情，所以不得自编与案件有关的回忆、秘密或行踪，以免和规划冲突。向导里除主角设定和弱点外的人物选项可能含有秘密，因此交给规划角色。N8 的提前揭底警报只以固定文字转达给写手，原文写入日志。`final_commit` 按 N8 的 `lie_checks` 记账，只有标为 `on_page` 或未提及的条目才算写到。没有谎言的书不会收到 `lies`。

章节摘要的 `claims` 单独保存角色说过、但正文没有证实的话，避免后续章节把谎言当成事实。自查会同步修正正文与摘要。

**跨章重复**（`memory/repeated_phrases.py`）：每章开写前，程序取前三章已发布的正文，数出反复出现的短语（4 到 12 个词；不计对白、日期、标题、句中的人名，以及更长的整段引文），不调用模型。对白角色和写手拿到前几章已经用滥的短语（`worn_phrases`），自查拿到本章与前几章重合的短语（`repeated_phrases`），用单独的 `habit_edits` 替换（每章最多 10 处），由它们判断哪些是该换掉的动作，哪些是地名或物件名。对白另查：自查还会拿到本章人物又说了一遍的原话（`repeated_lines`，忽略标点，最多 10 条），引用、宣读和坚持旧说法的除外。程序另从叙述里提取“没做某事”的句子（排除对白、标题和主角的认知/心理否定句）；超过 3 处时以 `negated_actions`（最多 12 句）交给自查，并提示自查同时换写上一章令人印象深刻的标志性措辞。程序还从对白分句中统计反复出现的 1 到 2 词称呼或口头语（至少 3 次，最多 5 个，排除人名、常见应答及整句仅一两词的短话），以 `pet_words` 只交给自查；自查与 N7 只保留物件的首次完整描写，再次出现时用简名。N4 规划章尾和 N8 审查 `Seen before` 时均须对照最近两章的开头与结尾避免重复。N3 记录说话习惯时不写例句和动作，因为它们会长期留在人物资料里，被后面的章节照抄。

**前文原文**（`memory/earlier_text.py`）：每次只查询一次本书在本章之前已发布的正文（按章号升序），最近三章供重复检查使用，全部章节整理为不可变的 `EarlierText(text, chapters)`（`text` 为 `<earlier_chapters>` 内容，每章前标明 `[Chapter N]`，上限 60,000 个英文单词；超出时保留开头三章和尽量多的最近整章，中间被略去的章节写明由历史摘要代替；`chapters` 为原文包含的章号集合）。只有 N4、N5、自查和 N8 能看到原文；N3、N6、N7、N9、N10 不看（N7 不看是为了防止照抄旧句子，所需事实由 N5 写进 `exact_facts`）。`<earlier_chapters>` 紧跟在 `<system_instruction>` 之后，不放入 `task_input`，这样返工时前缀不变便于缓存，也不会混入 L3 检索词。在 `assemble_context` 组装上下文时，只对拿到原文的 N4、N5、N8、且只对 `chapters` 包含的章节做纯函数瘦身（不改动传入数据，也不改动数据库）：`level0_full` 条目只保留 `chapter_id`、`title`、`summary_200`、`unresolved_threads`；`level1_summaries` 条目去掉 `claims`；被略去的章节、`level2`、`level3` 以及 N3、N6、N7、N9、N10 的历史全部保持原样。已不再向 N5、N8 传递 `recent_facts`（最近几章的原文已在 `<earlier_chapters>` 中）。

提示词与生成内容均为英文，面向美国读者；所有节点共用的规则集中在 `agents/prompts.py` 的 `SHARED_RULES`。建书时人物设定会在 `Psycho_Matrix` 中为主角和配角保存 `appearance`（三四处陌生人第一眼注意到的具体细节）；因 N7 不读取 `Psycho_Matrix`，由 N5 在重要人物首次出场或主角第一次近距离看见对方时将其中的两三处转写入 `exact_facts`，并交代睡处与缺觉饥寒的后果；N7 写出人物的直观感受和眼前的人，而非只列利弊清单；N9 发现关键时刻只汇报决定而不让读者感到冲击时，将 `emotional_impact` 压到不超过 5。连续 3 章的最高张力达到 9 时，下一章强制为低张力的“喘息章”。

质量门控 `src/ai_novel/factory/quality_gate.py` 使用 `math.isfinite` 校验所有分数，拒绝 `bool`、非数值、`NaN`、`Infinity` 与 `-Infinity`。以下任一条件均判失败：

- N3 触发否决
- N7 正文为空
- 正文退回改过一次后，仍有超过 10 个中日韩字符（同一处文字重复出现只算一次）
- N8 非 `Pass`，或任一评分非法/低于 `QA_Thresholds`
- N9 非 `Pass`，或任一评分非法，或 `< 6` 维度数 `≥ 3`
- 任一节点进入回退（fallback）

初始化默认阈值：`logic_consistency_min=7`、`plot_progression_min=7`、`pacing_hook_min=6`、`information_density_min=6`、`thematic_alignment_min=6`。

## 记忆分层

所有记忆层均通过 `PGPool` 持久化在 PostgreSQL 表中，无本地文件索引：

- **L1（`l1_buffers`、`chapter_summaries`）**：`L1Buffer` 管理滑动窗口（节拍、事件、近期正文）与章节摘要，读取时严格校验 JSONB 列表结构。`L1Compressor` 从 `chapter_summaries` 派生分层压缩历史并写回 `l1_buffers.compressed_history`。数据库仍存完整历史；仅在 `assemble_context` 为收到 `<earlier_chapters>` 原文的环节（N4、N5、N8）组装提示词时，用纯函数对原文包含的章节瘦身：`level0_full` 只留 `chapter_id`、`title`、`summary_200`、`unresolved_threads`，`level1_summaries` 去掉 `claims`；原文被略去的章节、`level2`/`level3` 以及 N3、N6、N7、N9、N10 不受影响。
- **L2（`l2_documents`、`l2_archives`）**：所有 L2 全局状态必须通过 `L2Store` 读写，每行对应一个 AMS 文档。`TimelineEngine`、`POVRegistry`、`TensionTracker` 保存前均先校验既有行结构，防止静默覆盖损坏数据。默认初始化 13 个模块：`World_Codex`、`Genre_Engine`、`Psycho_Matrix`、`Story_Graph`、`Voice_Fingerprints`、`Prose_Style_Guide`、`QA_Thresholds`、`Thematic_Anchor`、`Visual_DNA`、`Character_Graph`、`Timeline_Engine`、`POV_Registry`、`Tension_Architecture`。线性增长数组超出热窗口后由 `DataLifecycle` 归档至 `l2_archives`。
- **L3（`l3_chunks`）**：`VectorStore` 基于 `pgvector` 存储 384 维 L2 归一化向量（`BAAI/bge-small-en-v1.5`；只有检索语句加官方查询前缀，段落不加），使用内积算子 `<#>` 与 `vector_ip_ops` 索引，支持 `metadata @>` JSONB 过滤与按章节删除。`L3Index` 复用同一张 `l3_chunks` 表执行关键词检索。应用与检索入口校验模型维度与数据库列维度一致。换模型后旧向量作废：迁移会清空向量但保留段落，检索跳过没有向量的段落，写章节时记录警告；`ai-novel reindex` 在项目锁内用已发布章节重建，单本失败不影响其他书。
- **检查点（`checkpoints`）**：`CheckpointManager` 保存并原子恢复 `state` 与 `l2_snapshot` JSONB 快照。

## PostgreSQL 表结构

表结构与触发器由 Alembic（`migrations/versions/`）管理，`0001` 建立全部表，之后的改动各自新增迁移：

| 分区 | 表 |
| --- | --- |
| 项目与正文 | `projects`、`chapters` |
| 读者与互动 | `users`、`reading_progress`、`subscriptions`、`feedbacks`、`user_interactions`、`plot_choices`、`plot_votes`、`character_polls`、`character_votes` |
| 调度 | `scheduler_config`、`publishing_queue` |
| 记忆与检索 | `l1_buffers`、`chapter_summaries`、`l2_documents`、`l2_archives`、`l3_chunks`、`checkpoints` |

所有时间戳列统一为 `TIMESTAMPTZ`，应用层与触发器均使用 UTC。删除项目时，`ProjectRepository.delete()` 借助外键级联删除子表记录，并在同一事务中清理 `user_interactions` 中 `data->>'project_id'` 匹配的历史记录。

## 调度与并发控制

`scheduler_config` 为单行配置表（数据库 `CHECK` 约束与应用层双重校验上下界与有限性），默认值：

| 字段 | 默认值 |
| --- | --- |
| `cooldown_minutes` | `5` |
| `timezone` | `America/Los_Angeles` |
| `lock_timeout_minutes` | `30` |
| `default_window_hours` | `4` |

只读命令（如 `status`、`SchedulerConfig.load()`）不会向数据库写入默认配置行；写路径（`confirm`、`config`、`run-cycle`）才会按需初始化。

调度器通过两级 PG 并发原语取代旧版文件锁：

1. `TimeSlottedScheduler._claim_pending_due()` 使用 `FOR UPDATE OF q SKIP LOCKED` 原子抢占单个到期的 `serializing` 项目。若该项目的锁正被占用（例如正在人工续写），同一轮会继续尝试下一个到期项目。
2. 生成章节、修改项目配置、人工续写、重建索引与删除项目均持有会话级 `PGPool.advisory_lock("project:<project_id>")`；`maintain --all` 持有 `PGPool.advisory_lock("maintenance:all")`。进程异常退出断开连接时，PostgreSQL 自动释放锁。

生成过程抛出异常时（如 LLM 接口报错、提交失败），该项目按连续失败次数推迟下一次自动重试：15 分钟、30 分钟、1 小时……最长 6 小时，期间调度器照常处理其他项目。次数与原因记录在 `publishing_queue`，可用 `ai-novel status` 查看；任意一章成功提交后清零，人工 `continue` 不受等待限制。质量门控未通过不走此逻辑，仍直接挂起项目。

会话级锁可能在 LLM 生成期间随连接断开而丢失，因此失败回滚（恢复检查点）与熔断挂起前必须在同一事务内锁定项目行，并确认该章仍未发布。

另有两把事务级 advisory lock：

- `schedule:windows`：`confirm` / `config` 检查时间窗冲突到写入期间持有，避免两个项目同时占用重叠窗口。
- `project-delete:<project_id>`：投票持共享锁，删除项目持独占锁，避免两者死锁，也避免持续投票使删除一直等待。

`NovelOrchestrator.config_project()` 仅更新 `schedule` 与 `title` 字段，避免覆盖并发提交的 `progress` 与 `quality_gate`。

## HTTP 边界

FastAPI 应用位于 `src/ai_novel/api/server.py`，路由拆分为 `novels`、`chapters`、`choices`、`polls`、`users`、`stats`。

- 需要身份校验的接口先执行 `require_user()`，再解析项目或查询业务数据。
- `api_token` 使用 UTF-8 字节级 `secrets.compare_digest` 恒定时间比对。
- 只读接口严禁打开写事务（`PGPool.transaction()`）。
- 详细契约见 [后端 API 接口文档](api.md)。

## LLM 与演示模式

CLI 启动时加载仓库根目录 `.env`。配置 `DEEPSEEK_API_KEY` 后默认使用 `https://api.deepseek.com` 的 `deepseek-flash`；可用 `DEEPSEEK_BASE_URL` 与 `DEEPSEEK_MODEL` 换成其他 OpenAI 兼容服务，地址不是 DeepSeek 时必须写明模型名。模型因输出上限被截断时直接报错，不使用不完整的文本。未配置密钥时，生成命令直接报错并拒绝写入；仅在显式设置 `AI_NOVEL_FAKE_LLM=1` 时启用返回 `{}` 的演示模型。

## 源码分区

| 路径 | 职责 |
| --- | --- |
| `src/ai_novel/cli.py` | 命令行入口（含 `export` 按需导出 Markdown、`reindex` 重建向量索引） |
| `src/ai_novel/db/` | `PGPool` 与无状态 PostgreSQL 仓库（`project_repo`、`chapter_repo`、`user_repo`、`interact_repo`、`queue_repo`） |
| `src/ai_novel/orchestrator/` | 编排器、内存暂存初始化、分布式调度器与配置 |
| `src/ai_novel/factory/` | 单章 LangGraph、统一质量门控与语言检查 |
| `src/ai_novel/agents/` | 各节点提示词、调用封装与摘要解析 |
| `src/ai_novel/memory/` | L1/L2/L3、`pgvector` 向量库、归档与检查点 |
| `src/ai_novel/interact/` | 剧情抉择与角色投票服务 |
| `src/ai_novel/user/` | 读者账号、阅读进度与互动记录服务 |
| `src/ai_novel/api/` | FastAPI 无状态读者侧 HTTP 服务 |
| `migrations/` | Alembic 数据库迁移脚本 |

## 架构不变量守卫

运行以下命令验证静态不变量（要求 0 violations）：

```bash
PYTHONPATH=src .venv/bin/python scripts/check_invariants.py
```

测试位于 `tests/`，使用 `TEST_DATABASE_URL` 指向的独立测试库（如 `ai_novel_test`），每个用例结束后自动 `TRUNCATE ... CASCADE` 隔离。标记为 `slow` 的测试会加载真实本地 embedding 模型。
