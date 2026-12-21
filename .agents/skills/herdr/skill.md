---
name: herdr
description: "Control Herdr App for Mac (herdr-core `hc` + `herdr-app`) to coordinate coding agents (e.g. `pi`) and terminal spaces. Use ONLY when the user explicitly asks to use Herdr / `hc` to inspect, message, wait on, or launch agents/terminals/spaces. Requires `$HC_TERMINAL_ID` / `$HC_TERMINAL_SOCKET`."
---

# Herdr App for Mac (`hc` + `herdr-app`)

This workspace runs inside **Herdr App for Mac**, backed by two CLIs:
- **`hc`** (`herdr-core`): runs and coordinates live terminals & coding agents (`ls`, `get`, `send`, `wait`, `read`, `run`, `interrupt`). **Primary tool for driving `pi` agent.**
- **`herdr-app`**: controls the desktop window's spaces, tabs, panes, layouts, and focus.

> **Do NOT use the legacy TUI `herdr` CLI or check `HERDR_ENV=1`.** Verify environment with `$HC_TERMINAL_ID` and `$HC_TERMINAL_SOCKET`.

## 1. Authoritative Dynamic Manuals (Read On Demand)

- Full `hc` agent/terminal manual: `hc --skill` (or `hc <subcommand> --help`)
- Full `herdr-app` window/space manual: `herdr-app --skill` (or `herdr-app commands`)
- Only when asked to customize Herdr App UI/layouts/mods: read `~/.config/herdr-app/AGENTS.md`

## 2. Daily Agent Orchestration (`hc`)

Your own terminal address is `$HC_TERMINAL_ID`. Never hardcode terminal IDs across sessions; discover live addresses first:

```sh
hc ls                                  # list all live terminals (ID, agent, where, status)
hc get <t>                             # inspect status, cwd, labels, first_message
hc send <t> "<task>"                   # submit prompt (paste + enter)
hc send --wait <t> "<task>"            # submit and wait until settled
hc wait <t>                            # wait until <t> stops working (default 180s check-in)
hc wait --children all                 # wait for child agents launched by you
hc read --lines 100 <t>                # read visible screen + scrollback
hc interrupt <t>                       # interrupt current turn without killing the process
```

Launching a new interactive agent (always use `--bg`, never one-shot print mode like `pi -p`):

```sh
hc run --bg --name pi-dev --cwd /Users/ltc/Downloads/pi-ios pi --provider deepseek --model deepseek-flash --thinking max
hc wait pi-dev
hc send pi-dev "Read AGENTS.md first. <narrow scoped task>. Do NOT touch /Users/ltc/Downloads/pi."
```

## 3. Critical Guardrails for `pi-ios` Collaboration

1. **Review via Git, not terminal screenshots**: TUI alternate-screen scrollback can truncate long diffs or logs. After `hc wait` settles, inspect real changes with `git status` / `git diff` and re-run verification gates directly.
2. **Never blindly resend after timeout or error**: `hc wait` defaults to a 180s check-in (`reason: timeout`), and high-effort models (`effort: max`) frequently think/iterate for 3–6 minutes. Always run `hc get <t>` and `hc read --lines 60 <t>` before deciding whether to wait again or re-prompt.
3. **Handle `blocked` safely**: If `<t>` enters `blocked` (approval/question dialog), run `hc read --lines 60 <t>` and consult the user before sending keys (`hc keys <t> ...`).
4. **Never disrupt the user's session**: Never run `hc server stop` / `hc server restart`, never `hc kill` terminals you did not create, and do not switch window focus (`herdr-app do ... --focus false`) unless requested.
5. **Respect `pi-ios` boundaries**: Every delegated task prompt must keep writes strictly inside `/Users/ltc/Downloads/pi-ios` (never `/Users/ltc/Downloads/pi`) and name explicit verification commands from `AGENTS.md`.
