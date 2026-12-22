@AGENTS.md

## Claude Code 专用说明

项目规则只写在 `AGENTS.md`，由上面一行导入；本文件只放 Claude Code 特有的内容，不要在这里重复规则。

- `.claude/skills/` 是 `.agents/skills/` 的副本，来源与改写记录见 `.agents/pstack-SOURCE.md`。修改 skill 时两处一起改。
- 这些 skill 与 `AGENTS.md` 冲突时，以 `AGENTS.md` 为准。尤其是：推送、合并、调用付费 API 之前必须先征得用户同意，即使 skill 写着“直接做，不用问”。
- skill 是按 Antigravity 写的，在 Claude Code 里这样对应：
  - `invoke_subagent` → `Agent` 工具；`TypeName: "self"` → `general-purpose`，`TypeName: "research"` → `Explore`。
  - `Workspace: "branch"` 或 `"share"` → `isolation: "worktree"`；`"inherit"` → 不设 `isolation`。
  - `Model: "inherit"` → 不设 `model`。
  - `<appDataDir>/brain/…/transcript.jsonl` → `~/.claude/projects/` 下当前会话的 `.jsonl`。
