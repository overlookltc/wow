# pstack Project-Level Skills Source & Adaptation Log

- **Upstream repository**: `https://github.com/cursor/plugins/tree/main/pstack`
- **Pinned commit SHA**: `6e5454d3122958dd6a90e7299668a37cf2440ec3`
- **Target runtime**: Antigravity project-level skills (`.agents/skills/<name>/SKILL.md`, strictly project-scoped, zero writes to `~/.gemini/`, `~/.cursor/`, or `~/.claude/`).
- **Existing project skill preserved**: `.agents/skills/herdr/skill.md` (untouched).

## Installed (49 skills)

- **Functional skills (25)**:
  `architect`, `arena`, `benchmark-checklist`, `blast-radius`, `bro`, `correct`,
  `create-verification-skill`, `figure-it-out`, `how`, `in-your-own-words`,
  `interrogate`, `ketchup`, `maintain-verification-skill`, `no-comments`,
  `no-prose`, `poteto-mode`, `reframe`, `sharpen`, `show-me-your-work`,
  `swarm`, `tdd`, `teach`, `technical-writing`, `unslop`, `why`
- **Principle skills (24)**:
  all 24 `principle-*` skills from upstream `pstack/skills/`.

## Excluded (11 skills)

- `typescript-best-practices` (Python repo, no `.ts`/`.tsx`)
- `make-bot-ui` (Cursor/Grok Bot webhook + Tailscale specific)
- `setup-pstack` (writes global `~/.cursor/rules/pstack-models.mdc`)
- `poteto-help` (references full plugin list, `cursor-team-kit`, and global rule paths)
- `automate-me`, `recall`, `reflect` (depend on `~/.cursor/` transcripts or plugin cache)
- `ketchup-video` (video generation overhead)
- `statechart` (497 files / 3.25 MB for TLA+ / Lean 4)
- `create-formal-verification-skill`, `maintain-formal-verification-skill` (paired with `statechart`)

## Dropped Cursor / bun-only files from `poteto-mode` (16 files)

- `references/bugbot-triage.md`
- `scripts/bootstrap.ts`, `scripts/bun.lock`, `scripts/package.json`
- `scripts/watch-pr/**`

## Antigravity Adaptations Applied

1. **Frontmatter cleanup**: removed Cursor-only `disable-model-invocation`, `icon`, and `color` keys across all 49 `SKILL.md` files; kept `name` and `description`.
2. **`poteto-mode/SKILL.md`**: mapped `Task`/`poteto-agent` to `invoke_subagent` (`TypeName: "self"`, `Model: "inherit"` by default), removed dependency on `~/.cursor/rules/pstack-models.mdc` and `setup-pstack`, noted `cursor-team-kit` tools are not installed.
3. **`poteto-mode/playbooks/{babysit,eval,session-pickup,shipping}.md`**: replaced `scripts/watch-pr` and `bugbot-triage.md` refs with `gh` CLI equivalents, and replaced `~/.cursor/projects/*/` transcript paths with `<appDataDir>/brain/<conversation-id>/.system_generated/logs/transcript.jsonl`.
4. **`arena/SKILL.md`, `swarm/SKILL.md`, `interrogate/SKILL.md`, `how/SKILL.md`**: replaced global `pstack-models.mdc` and Cursor `generalPurpose`/`cloud`/`readonly` fields with Antigravity `invoke_subagent` equivalents (`TypeName: "self"` or `"research"`, `Workspace: "branch"`/`"share"`/`"inherit"`). Added a note in `swarm/SKILL.md` not to invoke the built-in `swarm` tool unless the user explicitly invokes `/swarm`.
5. **`no-comments/SKILL.md`**: copied upstream `agents/comment-sicko.md` rubric (frontmatter stripped) to `no-comments/references/comment-sicko.md` and pointed step 1 to it via `invoke_subagent`.
6. **`show-me-your-work/SKILL.md`**: replaced Cursor transcript path and vendor-check text with Antigravity transcript path and `invoke_subagent`.
7. **`principle-type-system-discipline/SKILL.md`**: removed dangling reference to excluded `typescript-best-practices`.
