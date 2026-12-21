import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.utils import (
    InvalidManifestError,
    load_project_manifest,
    read_manifest_current_chapter,
    resolve_project_location,
)

logger = logging.getLogger(__name__)

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class LLMNotConfiguredError(RuntimeError):
    """Raised when a command needs the LLM but no API key is configured."""


# Demo-only fake LLM. Only used when AI_NOVEL_FAKE_LLM=1 is set explicitly.
class SimpleLLM:
    def invoke(self, _prompt: str) -> str:
        return "{}"

    def __call__(self, _prompt: str) -> str:
        return self.invoke(_prompt)


class MissingLLM:
    """Placeholder used when DEEPSEEK_API_KEY is absent.

    Commands that don't touch the LLM (status, serve, ...) keep working;
    any generation attempt fails loudly instead of publishing fake content.
    """

    def invoke(self, _prompt: str) -> str:
        raise LLMNotConfiguredError(
            "DEEPSEEK_API_KEY is not set; refusing to generate content. "
            "Set the key in .env (or AI_NOVEL_FAKE_LLM=1 for a local demo only)."
        )

    def __call__(self, _prompt: str) -> str:
        return self.invoke(_prompt)


def _build_llm():
    model = os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash"
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        if os.environ.get("AI_NOVEL_FAKE_LLM") == "1":
            print("Warning: AI_NOVEL_FAKE_LLM=1 — using demo fake LLM, output is NOT real content.", file=sys.stderr)
            return SimpleLLM()
        return MissingLLM()

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise LLMNotConfiguredError("langchain-openai is not installed; cannot build the LLM client.") from e

    chat = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://api.deepseek.com",
        temperature=0.8,
        max_tokens=16000,
    )

    class LangChainLLM:
        def __init__(self, chat_model):
            self.chat = chat_model

        def invoke(self, prompt: str) -> str:
            msg = self.chat.invoke([("human", prompt)])
            return str(msg.content)

        def __call__(self, prompt: str) -> str:
            return self.invoke(prompt)

    return LangChainLLM(chat)


def _resolve_project_location(workspace: Path, project_id: str) -> tuple[Path, str] | None:
    from ai_novel.utils import resolve_project_location

    try:
        located = resolve_project_location(workspace, project_id)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return None
    if located is None:
        print(f"Error: Project '{project_id}' not found.", file=sys.stderr)
        return None
    return located


def _resolve_project_dir(workspace: Path, project_id: str) -> Path | None:
    located = _resolve_project_location(workspace, project_id)
    return located[0] if located else None


def _canonical_cli_project_id(workspace: Path, project_id: str) -> str:
    """Validate an existing project directory under Option A; keep legacy ids when absent."""
    from ai_novel.utils import resolve_project_location

    located = resolve_project_location(workspace, project_id)
    return located[1] if located is not None else project_id


def _same_named_project_dir_exists(workspace: Path, value: str) -> bool:
    from ai_novel.utils import validate_path_segment

    try:
        validate_path_segment(value, field_name="project_id")
    except ValueError:
        return False
    candidate = workspace / value
    try:
        return candidate.exists() or candidate.is_symlink()
    except OSError:
        return False


def _resolve_project_selector(workspace: Path, arg: str, list_project_ids) -> str:
    """Resolve a positional selector: exact project directory name wins over 1-based index."""
    if _same_named_project_dir_exists(workspace, arg):
        return arg
    try:
        idx = int(arg)
    except (TypeError, ValueError):
        return arg
    project_ids = list_project_ids()
    if 1 <= idx <= len(project_ids):
        return project_ids[idx - 1]
    print(f"Invalid index: {idx} (valid: 1-{len(project_ids)})", file=sys.stderr)
    sys.exit(1)


def _acquire_scheduler_lock(orch: NovelOrchestrator):
    from filelock import FileLock, Timeout

    lock = FileLock(str(orch._scheduler._lock_path))
    try:
        lock.acquire(timeout=orch._scheduler.config.lock_timeout_seconds)
    except Timeout:
        print("Another cycle is running (locked).")
        return None
    return lock


class _CLIArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = _CLIArgumentParser(prog="ai-novel")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("direction", nargs="*")

    p_confirm = sub.add_parser("confirm")
    p_confirm.add_argument("pid", nargs="?")
    p_confirm.add_argument("--window", default=None)
    p_confirm.add_argument("--max-chapters", dest="max_chapters", type=int, default=1)
    p_confirm.add_argument("--force", action="store_true")

    p_config = sub.add_parser("config")
    p_config.add_argument("pid", nargs="?")
    p_config.add_argument("--window", default=None)
    p_config.add_argument("--max-chapters", dest="max_chapters", type=int, default=None)
    p_config.add_argument("--title", default=None)
    p_config.add_argument("--force", action="store_true")

    sub.add_parser("run-cycle")
    sub.add_parser("schedule")

    p_status = sub.add_parser("status")
    p_status.add_argument("--verbose", action="store_true")

    p_continue = sub.add_parser("continue")
    p_continue.add_argument("pid", nargs="?")

    p_delete = sub.add_parser("delete")
    p_delete.add_argument("pid", nargs="?")
    p_delete.add_argument("--force", action="store_true")

    p_maintain = sub.add_parser("maintain")
    p_maintain.add_argument("pid", nargs="?")
    p_maintain.add_argument("--all", dest="all_projects", action="store_true")

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--port", type=int, default=8001)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--reload", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("pid")
    p_run.add_argument("chapter_seq", type=int)

    p_user = sub.add_parser("user")
    user_sub = p_user.add_subparsers(dest="user_command", required=True)
    p_user_get = user_sub.add_parser("get")
    p_user_get.add_argument("user_id")
    p_user_progress = user_sub.add_parser("progress")
    p_user_progress.add_argument("user_id")
    p_user_progress.add_argument("project_id")
    p_user_progress.add_argument("chapter_seq", nargs="?", type=int, default=0)
    p_user_interactions = user_sub.add_parser("interactions")
    p_user_interactions.add_argument("user_id")
    p_user_feedback = user_sub.add_parser("feedback")
    p_user_feedback.add_argument("user_id")
    p_user_feedback.add_argument("content", nargs="+")
    p_user_subscribe = user_sub.add_parser("subscribe")
    p_user_subscribe.add_argument("user_id")
    p_user_subscribe.add_argument("project_id")

    p_interact = sub.add_parser("interact")
    interact_sub = p_interact.add_subparsers(dest="interact_command", required=True)
    p_choices = interact_sub.add_parser("choices")
    p_choices.add_argument("pid")
    p_vote = interact_sub.add_parser("vote")
    p_vote.add_argument("user_id")
    p_vote.add_argument("choice_id")
    p_vote.add_argument("option_id")
    p_close = interact_sub.add_parser("close")
    p_close.add_argument("choice_id")
    p_polls = interact_sub.add_parser("polls")
    p_polls.add_argument("pid")
    p_heat = interact_sub.add_parser("heat")
    p_heat.add_argument("pid")
    p_poll = interact_sub.add_parser("poll")
    poll_sub = p_poll.add_subparsers(dest="poll_command", required=True)
    p_poll_create = poll_sub.add_parser("create")
    p_poll_create.add_argument("pid", nargs="?")
    return parser


def _print_conflict_result(result: dict) -> None:
    """Pretty-print window conflict info."""
    print("Window conflict detected!\n")
    print("  Conflicts:")
    for c in result.get("conflicts", []):
        print(f"  - {c['title']} ({c['project_id']}): {c['existing_window']}")
        print(f"    Overlap: {c['overlap']}")
    sugg = result.get("suggestions", [])
    if sugg:
        print(f"\n  Available windows ({len(sugg)}):")
        for i, s in enumerate(sugg[:8], 1):
            print(f"  [{i}] {s}")
    print("\n  Use --force to override.")


def _invalid_interactive_choice(choice: str, count: int) -> None:
    text = choice.strip()
    try:
        idx = int(text)
    except ValueError:
        print(f"Invalid input: {text!r} is not a number.", file=sys.stderr)
        sys.exit(1)
    if not 1 <= idx <= count:
        print(f"Invalid selection: {idx} (valid: 1-{count})", file=sys.stderr)
        sys.exit(1)


def _interactive_select_novel(workspace: Path, prompt: str = "选择小说") -> str | None:
    """List every discovered project and let the user pick by index."""
    from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
    sched = TimeSlottedScheduler(workspace)
    novels = [(m.project_id, m.title, m.status, m.progress.get("current_chapter", 0))
              for m, _ in sched.discover_projects()]
    if not novels:
        print("No novels found.")
        sys.exit(1)
    print(f"\n  {prompt}:\n")
    for i, (nid, title, status, ch) in enumerate(novels, 1):
        print(f"  [{i}] {(title or nid)[:50]}")
        print(f"       {status} | {ch} 章")
    print()
    choice = input("  输入序号 (q 退出): ").strip()
    if choice.lower() == "q":
        return None
    _invalid_interactive_choice(choice, len(novels))
    return novels[int(choice) - 1][0]


def main():
    # Load .env only when the CLI actually runs — importing this module must not
    # mutate the process environment (tests import it).
    load_dotenv(_ENV_FILE)
    from ai_novel.orchestrator.init_phase import InitPhaseError
    from ai_novel.orchestrator.app import ProjectAlreadyExists
    try:
        _main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
    except EOFError:
        print("Error: Input ended unexpectedly (EOF).", file=sys.stderr)
        sys.exit(1)
    except (LLMNotConfiguredError, InitPhaseError, ProjectAlreadyExists, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _main():
    args = _build_parser().parse_args(sys.argv[1:])
    workspace = Path(os.environ.get("AI_NOVEL_WORKSPACE") or "workspace").resolve()
    cmd = args.command

    # ── init ────────────────────────────────────────────────────────
    if cmd == "init":
        llm = _build_llm()
        if not args.direction:
            if isinstance(llm, MissingLLM):
                raise LLMNotConfiguredError(
                    "DEEPSEEK_API_KEY is not set; refusing to start the interactive wizard. "
                    "Set the key in .env (or AI_NOVEL_FAKE_LLM=1 for a local demo only)."
                )
            from ai_novel.cli_wizard import InitWizard
            wizard = InitWizard(llm)
            profile = wizard.run()
            orch = NovelOrchestrator(workspace, llm)
            pid = orch.init_project(profile)
        else:
            direction = " ".join(args.direction)
            orch = NovelOrchestrator(workspace, llm)
            pid = orch.init_project(direction)
        print(f"Initialized project: {pid}")
        print(f"Workspace: {workspace}")
        print(f"Review proposal: {pid}/project_proposal.md")
        print(f"Next step: ai-novel confirm {pid} [--window HH:MM-HH:MM] [--max-chapters N]")

    # ── confirm (interactive if no args) ─────────────────────────────
    elif cmd == "confirm":
        pid: str | None = None
        if args.pid is not None:
            from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
            sched = TimeSlottedScheduler(workspace)
            pid = _resolve_project_selector(
                workspace,
                args.pid,
                lambda: [m.project_id for m, _ in sched.discover_projects()],
            )
            if _resolve_project_dir(workspace, pid) is None:
                sys.exit(1)
        else:
            pid = _interactive_select_novel(workspace, "选择要确认的小说")
            if not pid:
                return

        window = args.window
        if window and window.lower() == "none":
            window = None  # no window constraint
        max_ch = args.max_chapters
        force = args.force

        orch = NovelOrchestrator(workspace, None)
        result = orch.confirm_project(
            pid,
            preferred_time_window=window,
            max_chapters_per_day=max_ch,
            force=force,
        )
        if result.get("status") == "conflict":
            _print_conflict_result(result)
            sys.exit(1)
        elif result.get("status") == "confirmed":
            w = window or "None (no window)"
            print(f"Project '{pid}' confirmed — window: {w}, max chapters/day: {max_ch}")
        elif result.get("status") == "error":
            print(f"Error: {result.get('message', 'Unknown error')}")
            sys.exit(1)
        elif result.get("status") == "locked":
            print(f"Error: {result.get('message', 'Another cycle is running (locked).')}")
            sys.exit(1)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))

    # ── config (interactive if no args) ──────────────────────────────
    elif cmd == "config":
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

        pid: str | None = None

        if args.pid is not None:
            sched = TimeSlottedScheduler(workspace)
            pid = _resolve_project_selector(
                workspace,
                args.pid,
                lambda: [m.project_id for m, _ in sched.discover_projects()],
            )

        # interactive selection
        if pid is None:
            sched = TimeSlottedScheduler(workspace)
            novels_list = [(m.project_id, m.title, m.status, m.progress.get("current_chapter", 0))
                          for m, _ in sched.discover_projects()]
            if not novels_list:
                print("No novels found.")
                sys.exit(1)
            print("\n  选择要配置的小说:\n")
            for i, (nid, title, status, ch) in enumerate(novels_list, 1):
                print(f"  [{i}] {(title or nid)[:50]}")
                print(f"       {status} | {ch} 章")
            print()
            choice = input("  输入序号 (q 退出): ").strip()
            if choice.lower() == "q":
                return
            _invalid_interactive_choice(choice, len(novels_list))
            pid = novels_list[int(choice) - 1][0]

        if _resolve_project_dir(workspace, pid) is None:
            sys.exit(1)

        window = args.window
        if window is not None and window.lower() == "none":
            window = ""
        max_ch = args.max_chapters
        title = args.title
        force = args.force

        # if no flags passed, ask interactively
        if window is None and max_ch is None and title is None:
            print()
            w = input("  时间窗口 (HH:MM-HH:MM, 留空不变, none 移除): ").strip()
            if w:
                window = "" if w.lower() == "none" else w
            m = input("  每日章数 (留空不变): ").strip()
            if m:
                try:
                    max_ch = int(m)
                except ValueError:
                    print(f"Error: Invalid number of chapters per day: {m!r}", file=sys.stderr)
                    sys.exit(1)
            t = input("  书名 (留空不变): ").strip()
            if t:
                title = t
            print()

        orch = NovelOrchestrator(workspace, None)
        result = orch.config_project(
            pid,
            preferred_time_window=window,
            max_chapters_per_day=max_ch,
            title=title,
            force=force,
        )
        if result.get("status") == "conflict":
            _print_conflict_result(result)
            sys.exit(1)
        elif result.get("status") == "configured":
            print(f"Project '{pid}' reconfigured.")
            if title is not None:
                print(f"  title: {title}")
            if window is not None:
                print(f"  window: {window if window else 'None (removed)'}")
            if max_ch is not None:
                print(f"  max chapters/day: {max_ch}")
        elif result.get("status") == "error":
            print(f"Error: {result.get('message', 'Unknown error')}")
            sys.exit(1)
        elif result.get("status") == "locked":
            print(f"Error: {result.get('message', 'Another cycle is running (locked).')}")
            sys.exit(1)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))

    # ── run-cycle (new, replaces schedule) ──────────────────────────
    elif cmd in ("run-cycle", "schedule"):
        llm = _build_llm()
        orch = NovelOrchestrator(workspace, llm)
        result = orch.run_single_cycle()
        status = result.get("status", "unknown")
        if status == "locked":
            print("Another cycle is running (locked).")
            sys.exit(1)
        elif status == "idle":
            print("No project in active window. Idle.")
        elif status == "daily_done":
            print(f"Project '{result.get('project_id')}' completed daily chapters.")
        elif status == "cooldown":
            project_id = result.get("project_id")
            if project_id:
                print(f"Project '{project_id}' in cooldown.")
            else:
                print("Every in-window project is in cooldown.")
        elif status == "generated":
            print(
                f"Generated: {result['project_id']} chapter {result['chapter_seq']} "
                f"→ next at {result.get('next_scheduled_at', '?')}"
            )
        elif status == "reconciled":
            print(
                f"Accounted for {result['project_id']} chapter {result['chapter_seq']} "
                f"→ next at {result.get('next_scheduled_at', '?')}"
            )
        elif status == "suspended":
            print(
                f"Project '{result['project_id']}' chapter {result['chapter_seq']} "
                f"suspended (quality gate)."
            )
        elif status == "error":
            print(f"Error: {result.get('message', 'Unknown error')}")
            sys.exit(1)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))

    # ── status (new) ────────────────────────────────────────────────
    elif cmd == "status":
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
        sched = TimeSlottedScheduler(workspace)
        invalid = sched.invalid_manifest_ids()
        if invalid:
            print(f"Error: invalid manifest: {', '.join(invalid)}", file=sys.stderr)
            sys.exit(1)
        print(sched.get_status_table(verbose=args.verbose))

    # ── continue (auto-detect next chapter, interactive if no args) ──
    elif cmd == "continue":
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

        # discover all novels
        novels_data: list[dict] = []
        sched = TimeSlottedScheduler(workspace)
        for manifest, proj_dir in sched.discover_projects():
            novels_data.append({
                "project_id": manifest.project_id,
                "title": manifest.title,
                "status": manifest.status,
                "current_chapter": manifest.progress.get("current_chapter", 0),
                "total_words": manifest.progress.get("total_published_words", 0),
            })

        serializing = [n for n in novels_data if n["status"] in ("serializing", "suspended")]
        if not serializing:
            print("No serializing novels found.")
            sys.exit(1)

        # if argument given, resolve to project_id
        pid: str | None = None
        if args.pid is not None:
            pid = _resolve_project_selector(
                workspace,
                args.pid,
                lambda: [n["project_id"] for n in serializing],
            )

        # interactive selection
        if pid is None:
            print("\n  可续写的小说:\n")
            for i, n in enumerate(serializing, 1):
                title = (n["title"] or n["project_id"])[:40]
                print(f"  [{i}] {title}")
                print(f"       {n['status']} | 已写 {n['current_chapter']} 章 | {n['total_words']} 字")
            print()
            choice = input("  输入序号 (q 退出): ").strip()
            if choice.lower() == "q":
                return
            _invalid_interactive_choice(choice, len(serializing))
            pid = serializing[int(choice) - 1]["project_id"]

        # generate chapter
        project_dir = _resolve_project_dir(workspace, pid)
        if project_dir is None:
            sys.exit(1)
        llm = _build_llm()
        orch = NovelOrchestrator(workspace, llm)
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            manifest = load_project_manifest(project_dir)
            if manifest.status not in ("serializing", "suspended"):
                print(f"Error: Project '{pid}' is not serializing.")
                sys.exit(1)
            orch._scheduler.reconcile_committed_chapter(manifest, project_dir, orch=orch)
            if orch._scheduler.is_project_daily_complete(manifest, proj_dir=project_dir):
                print(f"Project '{pid}' completed daily chapters.")
                return
            seq = manifest.progress.get("current_chapter", 0) + 1
            print(f"\nContinuing {manifest.title} — generating chapter {seq}...")
            result = orch.run_chapter_for_project(pid, seq)
            manifest = load_project_manifest(project_dir)
            if manifest.status == "serializing":
                orch.final_commit(pid, result)
                orch.record_manual_chapter(pid)
                print(f"Chapter {seq} generated and committed.")
            else:
                print(f"Chapter {seq} suspended; not committed.")
        except (InvalidManifestError, ValueError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            lock.release()

    # ── delete (interactive, with confirmation) ─────────────────────
    elif cmd == "delete":
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
        import shutil

        from ai_novel.utils import safe_join, validate_path_segment

        sched = TimeSlottedScheduler(workspace)
        all_novels: list[dict] = []
        for manifest, proj_dir in sched.discover_projects():
            all_novels.append({
                "project_id": manifest.project_id,
                "title": manifest.title,
                "status": manifest.status,
                "current_chapter": manifest.progress.get("current_chapter", 0),
                "total_words": manifest.progress.get("total_published_words", 0),
                "dir": str(proj_dir),
            })

        force = args.force
        pid: str | None = None
        numeric_out_of_range = False
        if args.pid is not None:
            arg = args.pid
            if _same_named_project_dir_exists(workspace, arg):
                pid = arg
            else:
                try:
                    idx = int(arg)
                except ValueError:
                    pid = arg
                else:
                    if all_novels and 1 <= idx <= len(all_novels):
                        pid = all_novels[idx - 1]["project_id"]
                    else:
                        # Allow deleting a corrupt project whose directory name is numeric.
                        pid = arg
                        numeric_out_of_range = True
        elif not all_novels:
            print("No novels found.")
            sys.exit(1)

        # interactive selection
        novel: dict | None = None
        if pid is None:
            print("\n  可删除的小说:\n")
            for i, n in enumerate(all_novels, 1):
                title = (n["title"] or n["project_id"])[:40]
                size_kb = "?"
                try:
                    total = sum(f.stat().st_size for f in Path(n["dir"]).rglob("*") if f.is_file())
                    size_kb = f"~{total // 1024} KB"
                except Exception:
                    logger.debug("size scan failed for %s", n["dir"], exc_info=True)
                print(f"  [{i}] {title}")
                print(f"       {n['status']} | {n['current_chapter']} 章 | {size_kb}")
            print()
            choice = input("  输入序号 (q 退出): ").strip()
            if choice.lower() == "q":
                return
            _invalid_interactive_choice(choice, len(all_novels))
            novel = all_novels[int(choice) - 1]
            pid = novel["project_id"]
        else:
            novel = next((n for n in all_novels if n["project_id"] == pid), None)
            if novel is None:
                try:
                    validate_path_segment(pid, field_name="project_id")
                except ValueError as e:
                    print(f"Error: {e}", file=sys.stderr)
                    sys.exit(1)
                raw_candidate = workspace / pid
                if raw_candidate.is_symlink():
                    print(f"Error: symlink project directory is not allowed: {pid}", file=sys.stderr)
                    sys.exit(1)
                try:
                    fallback_dir = safe_join(workspace, pid)
                except ValueError as e:
                    print(f"Error: {e}", file=sys.stderr)
                    sys.exit(1)
                if fallback_dir.is_dir() and pid in sched.invalid_manifest_ids():
                    novel = {
                        "project_id": pid,
                        "title": pid,
                        "status": "unknown",
                        "current_chapter": 0,
                        "total_words": 0,
                        "dir": str(fallback_dir),
                    }
                elif numeric_out_of_range:
                    print(f"Invalid index: {pid} (valid: 1-{len(all_novels)})")
                    sys.exit(1)
                else:
                    print(f"Error: Project '{pid}' not found.", file=sys.stderr)
                    sys.exit(1)

        # compute size and stats
        proj_dir = Path(novel["dir"])
        file_count = 0
        total_size = 0
        chapter_count = len(list((proj_dir / "chapters").glob("CH_*.md"))) if (proj_dir / "chapters").exists() else 0
        checkpoint_count = len(list((proj_dir / "l2_checkpoint").iterdir())) if (proj_dir / "l2_checkpoint").exists() else 0
        try:
            for f in proj_dir.rglob("*"):
                if f.is_file():
                    file_count += 1
                    total_size += f.stat().st_size
        except Exception:
            logger.debug("size scan failed for %s", proj_dir, exc_info=True)

        # confirmation
        if not force:
            print(f"\n  ═══ 确认删除: {novel['title']} ═══")
            print(f"  项目文件: {file_count} 文件 (~{total_size // 1024} KB)")
            print(f"  包括: {chapter_count} 章正文, {checkpoint_count} 章 L2 快照, L1/L3 记忆")
            print("\n  ⚠️  此操作不可撤销！")
            confirm = input("\n  输入 \"DELETE\" 确认: ").strip()
            if confirm != "DELETE":
                print("  已取消。")
                return

        orch = NovelOrchestrator(workspace, None)
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            # delete project directory
            try:
                shutil.rmtree(proj_dir)
                print(f"\n  ✓ 已删除项目目录: {novel['title']}")
            except Exception as e:
                print(f"\n  ✗ 删除目录失败: {e}")
                sys.exit(1)

            # clean platform.db references
            try:
                platform_db = workspace / "platform.db"
                if platform_db.exists():
                    from ai_novel.db.connection import DBManager
                    with DBManager.transaction(platform_db) as conn:
                        for table in ["reading_progress", "subscriptions", "feedbacks", "plot_votes", "character_votes"]:
                            conn.execute(f"DELETE FROM {table} WHERE project_id = ?", (pid,))
                        conn.execute(
                            "DELETE FROM user_interactions WHERE json_extract(data, '$.project_id') = ?",
                            (pid,),
                        )
                    print("  ✓ 已清理全局引用 (platform.db)")
            except Exception as e:
                print(f"  ⚠ 清理全局引用时出现警告: {e}")

            # clean interact index
            try:
                if (workspace / ".interact_index.json").exists():
                    from ai_novel.interact.index import remove_project
                    remove_project(pid, workspace=workspace)
                    print("  ✓ 已清理交互索引")
            except Exception as e:
                logger.warning("interact index cleanup failed for %s", pid, exc_info=True)
                print(f"  ⚠ 清理交互索引失败: {e}")
        finally:
            lock.release()

    # ── maintain (manual daily maintenance) ───────────────────────────
    elif cmd == "maintain":
        if args.all_projects:
            if not workspace.exists():
                print("Running maintenance on all projects...")
                print("Maintenance complete.")
                return
            orch = NovelOrchestrator(workspace, None)
            lock = _acquire_scheduler_lock(orch)
            if lock is None:
                sys.exit(1)
            try:
                print("Running maintenance on all projects...")
                orch._daily_maintenance()
                print("Maintenance complete.")
            finally:
                lock.release()
            return

        pid: str | None = None
        if args.pid is not None:
            from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
            sched = TimeSlottedScheduler(workspace)
            pid = _resolve_project_selector(
                workspace,
                args.pid,
                lambda: [m.project_id for m, _ in sched.discover_projects()],
            )
        else:
            pid = _interactive_select_novel(workspace, "选择要维护的小说")
            if not pid:
                return

        if _resolve_project_dir(workspace, pid) is None:
            sys.exit(1)
        orch = NovelOrchestrator(workspace, None)
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            print(f"Running maintenance for: {pid}")
            orch._daily_maintenance(pid)
            print("Maintenance complete.")
        finally:
            lock.release()

    # ── serve (new: start API server) ─────────────────────────────────
    elif cmd == "serve":
        port = args.port
        host = args.host
        reload_flag = args.reload
        print(f"Starting API server on {host}:{port} (workspace: {os.environ.get('AI_NOVEL_WORKSPACE') or 'workspace'})")
        import uvicorn
        uvicorn.run(
            "ai_novel.api.server:app",
            host=host,
            port=port,
            reload=reload_flag,
            app_dir=str(Path(__file__).resolve().parents[1]),
        )

    # ── run ─────────────────────────────────────────────────────────
    elif cmd == "run":
        pid = args.pid
        seq = args.chapter_seq
        project_dir = _resolve_project_dir(workspace, pid)
        if project_dir is None:
            sys.exit(1)
        llm = _build_llm()
        orch = NovelOrchestrator(workspace, llm)
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            manifest = load_project_manifest(project_dir)
            if manifest.status not in ("serializing", "suspended"):
                print(f"Error: Project '{pid}' is not serializing.")
                sys.exit(1)
            orch._scheduler.reconcile_committed_chapter(manifest, project_dir, orch=orch)
            if orch._scheduler.is_project_daily_complete(manifest, proj_dir=project_dir):
                print(f"Project '{pid}' completed daily chapters.")
                return
            result = orch.run_chapter_for_project(pid, seq)
            manifest = load_project_manifest(project_dir)
            if manifest.status == "serializing":
                orch.final_commit(pid, result)
                orch.record_manual_chapter(pid)
                print(f"Chapter {seq} generated and committed.")
            else:
                print(f"Chapter {seq} suspended; not committed.")
        except (InvalidManifestError, ValueError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            lock.release()

    # ── user ────────────────────────────────────────────────────────
    elif cmd == "user":
        sub = args.user_command
        if sub == "get":
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            user = svc.get_or_create_user(args.user_id)
            print(json.dumps(user.model_dump(mode="json"), indent=2, ensure_ascii=False))
        elif sub == "progress":
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            chapter_seq = args.chapter_seq
            if chapter_seq < 0 or chapter_seq > 1_000_000:
                raise ValueError("chapter_seq must be between 0 and 1000000")
            located = resolve_project_location(workspace, args.project_id)
            if located is not None:
                project_dir, project_id = located
                current_chapter = read_manifest_current_chapter(project_dir)
                if chapter_seq > current_chapter:
                    raise ValueError(
                        f"chapter_seq {chapter_seq} exceeds published chapters ({current_chapter})"
                    )
            else:
                project_id = args.project_id
            svc.update_progress(args.user_id, project_id, chapter_seq, "", 0)
            prog = svc.get_progress(args.user_id, project_id)
            if prog:
                print(json.dumps(prog.model_dump(mode="json"), indent=2, ensure_ascii=False))
            else:
                print(json.dumps({}, indent=2))
        elif sub == "interactions":
            from ai_novel.utils import validate_path_segment
            validate_path_segment(args.user_id, field_name="user_id")
            platform_db = workspace / "platform.db"
            if not platform_db.exists():
                print(json.dumps([], indent=2, ensure_ascii=False))
                return
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            interactions = svc.list_interactions(args.user_id)
            print(json.dumps([i.model_dump(mode="json") for i in interactions], indent=2, ensure_ascii=False))
        elif sub == "feedback":
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            content = " ".join(args.content)
            fb = svc.submit_feedback(args.user_id, content)
            print(json.dumps(fb.model_dump(mode="json"), indent=2, ensure_ascii=False))
        elif sub == "subscribe":
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            project_id = _canonical_cli_project_id(workspace, args.project_id)
            current = svc.get_subscription(args.user_id, project_id)
            new_enabled = not current.enabled if current else True
            svc.set_subscription(args.user_id, project_id, new_enabled)
            sub_data = svc.get_subscription(args.user_id, project_id)
            if sub_data:
                print(json.dumps(sub_data.model_dump(mode="json"), indent=2, ensure_ascii=False))
            else:
                print(json.dumps({}, indent=2))

    # ── interact ────────────────────────────────────────────────────
    elif cmd == "interact":
        sub = args.interact_command
        if sub == "choices":
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, args.pid)
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            if not (project_dir / "novel.db").exists():
                print(json.dumps([], indent=2, ensure_ascii=False))
                return
            interact = InteractService(project_dir)
            choices = interact.list_plot_choices(canonical_id)
            print(json.dumps([c.model_dump(mode="json") for c in choices], indent=2, ensure_ascii=False))
        elif sub == "vote":
            from ai_novel.interact.service import InteractService
            choice_id = args.choice_id
            from ai_novel.interact import index
            choice_pid = index.get_choice_project(choice_id, workspace=workspace)
            if choice_pid is None:
                print("Error: Choice not found.")
                sys.exit(1)
            located = _resolve_project_location(workspace, choice_pid)
            if located is None:
                print("Error: Choice not found.")
                sys.exit(1)
            project_dir, canonical_id = located
            interact = InteractService(project_dir)
            try:
                choice = interact.vote_plot_choice(args.user_id, choice_id, args.option_id)
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                sys.exit(1)
            try:
                from ai_novel.user.service import UserService
                from ai_novel.user.models import UserInteraction
                voted_option = next(
                    (o for o in choice.options if o.option_id == args.option_id), None
                )
                status_text = voted_option.title if voted_option else args.option_id
                UserService(workspace).upsert_interaction(UserInteraction(
                    user_id=args.user_id,
                    interaction_type="plot_choice",
                    project_id=canonical_id,
                    chapter_seq=choice.chapter_seq,
                    choice_id=choice_id,
                    status=status_text,
                ))
            except Exception:
                logger.warning(
                    "recording user interaction failed (choice=%s user=%s)",
                    choice_id, args.user_id, exc_info=True,
                )
            print("Vote recorded.")
        elif sub == "close":
            from ai_novel.interact.service import InteractService
            choice_id = args.choice_id
            from ai_novel.interact import index
            choice_pid = index.get_choice_project(choice_id, workspace=workspace)
            if choice_pid is None:
                print("Error: Choice not found.")
                sys.exit(1)
            project_dir = _resolve_project_dir(workspace, choice_pid)
            if project_dir is None:
                print("Error: Choice not found.")
                sys.exit(1)
            interact = InteractService(project_dir)
            try:
                interact.close_plot_choice(choice_id)
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                sys.exit(1)
            print("Choice closed.")
        elif sub == "polls":
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, args.pid)
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            if not (project_dir / "novel.db").exists():
                print(json.dumps([], indent=2, ensure_ascii=False))
                return
            interact = InteractService(project_dir)
            polls = interact.list_character_polls(canonical_id)
            print(json.dumps([p.model_dump(mode="json") for p in polls], indent=2, ensure_ascii=False))
        elif sub == "heat":
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, args.pid)
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            if not (project_dir / "novel.db").exists():
                print(json.dumps({"ranking": []}, indent=2, ensure_ascii=False))
                return
            interact = InteractService(project_dir)
            ranking = interact.get_heat_ranking(canonical_id)
            print(json.dumps({"ranking": ranking}, indent=2, ensure_ascii=False))
        elif sub == "poll" and args.poll_command == "create":
            from ai_novel.interact.service import InteractService
            pid: str | None = None
            if args.pid is not None:
                from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
                sched = TimeSlottedScheduler(workspace)
                pid = _resolve_project_selector(
                    workspace,
                    args.pid,
                    lambda: [m.project_id for m, _ in sched.discover_projects()],
                )
            else:
                pid = _interactive_select_novel(workspace, "选择要创建角色投票的小说")
                if not pid:
                    return

            from datetime import datetime, timezone
            from ai_novel.orchestrator.scheduler import wall_clock
            located = _resolve_project_location(workspace, pid)
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            orch = NovelOrchestrator(workspace, None)
            lock = _acquire_scheduler_lock(orch)
            if lock is None:
                sys.exit(1)
            try:
                interact = InteractService(project_dir)
                week_label = wall_clock(
                    datetime.now(timezone.utc), orch._scheduler.config.timezone
                ).strftime("%Y-W%W")
                poll = orch._create_character_poll(project_dir, canonical_id, week_label, interact)
                if poll is None:
                    print(
                        f"Error: failed to create character poll for '{canonical_id}' "
                        "(missing Psycho_Matrix.json or no named characters).",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                print(f"Character poll created for: {canonical_id} ({week_label})")
            finally:
                lock.release()


if __name__ == "__main__":
    main()
