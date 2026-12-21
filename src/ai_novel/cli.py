import argparse
import json
import logging
import os
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

from ai_novel.db.chapter_repo import ChapterRepository, export_project_chapters
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.utils import (
    InvalidManifestError,
    load_project_manifest,
    validate_path_segment,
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

    Commands that don't touch the LLM (status, serve, export, ...) keep working;
    any generation attempt fails loudly instead of publishing fake content.
    """

    def invoke(self, _prompt: str) -> str:
        raise LLMNotConfiguredError(
            "DEEPSEEK_API_KEY is not set; refusing to generate content. "
            "Set the key in .env (or AI_NOVEL_FAKE_LLM=1 for a local demo only)."
        )

    def __call__(self, _prompt: str) -> str:
        return self.invoke(_prompt)


@contextmanager
def _pg_session() -> Iterator[None]:
    """Ensure ``PGPool`` is configured for a CLI command without closing caller-managed pools."""
    opened_here = False
    if not PGPool.is_configured():
        db_url = os.environ.get("DATABASE_URL")
        if not db_url:
            raise ValueError(
                "DATABASE_URL is not set; configure DATABASE_URL to connect to PostgreSQL."
            )
        PGPool.configure(db_url)
        opened_here = True
    try:
        yield
    finally:
        if opened_here:
            PGPool.close()


def _build_llm():
    model = os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash"
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        if os.environ.get("AI_NOVEL_FAKE_LLM") == "1":
            print(
                "Warning: AI_NOVEL_FAKE_LLM=1 — using demo fake LLM, output is NOT real content.",
                file=sys.stderr,
            )
            return SimpleLLM()
        return MissingLLM()

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise LLMNotConfiguredError(
            "langchain-openai is not installed; cannot build the LLM client."
        ) from e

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


# ── Legacy workspace helpers kept solely for P4/P5 orchestrator commands ──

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


def _same_named_project_dir_exists(workspace: Path, value: str) -> bool:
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
    """Resolve a positional selector for legacy workspace commands."""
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


# ── PostgreSQL selector & scheduling helpers ──────────────────────────────

def _resolve_pg_project_selector(arg: str, projects: list[ProjectManifest]) -> str:
    """Exact ``project_id`` match wins over 1-based index."""
    if any(p.project_id == arg for p in projects):
        return arg
    try:
        idx = int(arg)
    except (TypeError, ValueError):
        return arg
    if 1 <= idx <= len(projects):
        return projects[idx - 1].project_id
    print(f"Invalid index: {idx} (valid: 1-{len(projects)})", file=sys.stderr)
    sys.exit(1)


def _require_pg_project_or_exit(project_id: str) -> ProjectManifest:
    try:
        safe_id = validate_path_segment(project_id, field_name="project_id")
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    project = ProjectRepository().get(safe_id)
    if project is None:
        print(f"Error: Project '{project_id}' not found.", file=sys.stderr)
        sys.exit(1)
    return project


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


def _interactive_select_pg_novel(
    projects: list[ProjectManifest],
    prompt: str = "选择小说",
) -> str | None:
    if not projects:
        print("No novels found.")
        sys.exit(1)
    print(f"\n  {prompt}:\n")
    for i, proj in enumerate(projects, 1):
        ch = proj.progress.get("current_chapter", 0)
        print(f"  [{i}] {(proj.title or proj.project_id)[:50]}")
        print(f"       {proj.status} | {ch} 章")
    print()
    choice = input("  输入序号 (q 退出): ").strip()
    if choice.lower() == "q":
        return None
    _invalid_interactive_choice(choice, len(projects))
    return projects[int(choice) - 1].project_id


def _interactive_select_novel(workspace: Path, prompt: str = "选择小说") -> str | None:
    """Legacy workspace interactive selector for P4/P5 commands."""
    from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

    sched = TimeSlottedScheduler(workspace)
    novels = [
        (m.project_id, m.title, m.status, m.progress.get("current_chapter", 0))
        for m, _ in sched.discover_projects()
    ]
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


def _check_pg_window_conflicts(
    target_project_id: str,
    window_spec: str,
    projects: list[ProjectManifest],
    default_window_hours: float,
) -> dict | None:
    from ai_novel.orchestrator.scheduler import (
        compute_overlap,
        find_free_slots,
        format_window_hours,
        parse_window,
    )

    candidate = parse_window(window_spec)
    conflicts: list[dict] = []
    occupied: list[tuple[float, float]] = []
    for proj in projects:
        if proj.project_id == target_project_id:
            continue
        if proj.status not in ("serializing", "suspended"):
            continue
        existing_spec = proj.schedule.get("preferred_time_window")
        if not existing_spec:
            continue
        try:
            existing = parse_window(existing_spec)
        except ValueError:
            continue
        occupied.append(existing)
        overlap = compute_overlap(candidate, existing)
        if overlap:
            conflicts.append(
                {
                    "project_id": proj.project_id,
                    "title": proj.title,
                    "existing_window": existing_spec,
                    "overlap": overlap,
                }
            )
    if not conflicts:
        return None
    free_slots = find_free_slots(occupied, window_hours=default_window_hours)
    suggestions = [format_window_hours(s) + "-" + format_window_hours(e) for s, e in free_slots]
    return {"status": "conflict", "conflicts": conflicts, "suggestions": suggestions}


def _format_pg_status_table(
    projects: list[ProjectManifest],
    queue_entries: list[dict],
    cfg: SchedulerConfig,
    *,
    verbose: bool = False,
) -> str:
    from ai_novel.orchestrator.scheduler import wall_clock

    if not projects:
        return "No novels found."

    q_by_pid = {row["project_id"]: row for row in queue_entries}
    tz_name = cfg.timezone
    lines = [f"Projects ({len(projects)}) — timezone: {tz_name}"]
    for proj in projects:
        ch = proj.progress.get("current_chapter", 0)
        words = proj.progress.get("total_published_words", 0)
        window = proj.schedule.get("preferred_time_window") or "none"
        max_day = proj.schedule.get("max_chapters_per_day", 1)
        q = q_by_pid.get(proj.project_id)
        today_cnt = int(q["chapters_today"] or 0) if q else 0
        next_at = "-"
        if q and q.get("scheduled_at"):
            next_at = wall_clock(q["scheduled_at"], tz_name).strftime("%Y-%m-%d %H:%M")
        line = (
            f"  {proj.project_id:<20} {proj.status:<12} ch={ch:<4} words={words:<8} "
            f"win={window:<11} today={today_cnt}/{max_day} next={next_at} | {proj.title}"
        )
        lines.append(line)
        if verbose:
            q_status = q["status"] if q else "unscheduled"
            last_run = "-"
            if q and q.get("last_run_at"):
                last_run = wall_clock(q["last_run_at"], tz_name).isoformat()
            confirmed = (
                wall_clock(proj.confirmed_at, tz_name).isoformat()
                if proj.confirmed_at
                else "-"
            )
            lines.append(
                f"      queue={q_status} last_run={last_run} confirmed_at={confirmed}"
            )
    return "\n".join(lines)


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

    p_export = sub.add_parser("export")
    p_export.add_argument("project_id")
    p_export.add_argument("--out", required=True)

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
    p_user_create = user_sub.add_parser("create")
    p_user_create.add_argument("--user-id", dest="user_id", default=None)
    p_user_create.add_argument("--nickname", default="一个安静的读者")
    p_user_info = user_sub.add_parser("info")
    p_user_info.add_argument("user_id")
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


def main():
    # Load .env only when the CLI actually runs — importing this module must not
    # mutate the process environment (tests import it).
    load_dotenv(_ENV_FILE)
    from ai_novel.orchestrator.app import ProjectAlreadyExists
    from ai_novel.orchestrator.init_phase import InitPhaseError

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

    # ── init (P4/P5 orchestrator entrypoint) ────────────────────────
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

    # ── confirm (PG) ────────────────────────────────────────────────
    elif cmd == "confirm":
        from ai_novel.orchestrator.scheduler import compute_next_scheduled, parse_window, wall_clock

        if isinstance(args.max_chapters, bool) or args.max_chapters < 1:
            raise ValueError("max_chapters must be a positive integer.")
        window = args.window
        if window is not None and window.lower() == "none":
            window = None
        if window is not None:
            parse_window(window)

        with _pg_session():
            proj_repo = ProjectRepository()
            queue_repo = QueueRepository()
            projects = proj_repo.list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "选择要确认的小说")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)
            cfg = SchedulerConfig.load()
            if window is not None and not args.force:
                conflict = _check_pg_window_conflicts(
                    project.project_id,
                    window,
                    projects,
                    cfg.default_window_hours,
                )
                if conflict is not None:
                    _print_conflict_result(conflict)
                    sys.exit(1)

            now_utc = datetime.now(timezone.utc)
            local_now = wall_clock(now_utc, cfg.timezone)
            freq_hours = int(project.schedule.get("frequency_hours", 24) or 24)
            next_at = compute_next_scheduled(local_now, freq_hours, window).astimezone(timezone.utc)
            new_schedule = {
                **project.schedule,
                "frequency_hours": freq_hours,
                "preferred_time_window": window,
                "max_chapters_per_day": args.max_chapters,
            }
            with PGPool.transaction() as conn:
                proj_repo.update_status(
                    project.project_id,
                    "serializing",
                    confirmed_at=now_utc,
                    conn=conn,
                )
                proj_repo.update_schedule(project.project_id, new_schedule, conn=conn)
                queue_repo.upsert(project.project_id, next_at, conn=conn)

            w = window or "None (no window)"
            print(
                f"Project '{project.project_id}' confirmed — window: {w}, "
                f"max chapters/day: {args.max_chapters}"
            )

    # ── config (PG) ─────────────────────────────────────────────────
    elif cmd == "config":
        from ai_novel.orchestrator.scheduler import compute_next_scheduled, parse_window, wall_clock

        with _pg_session():
            proj_repo = ProjectRepository()
            queue_repo = QueueRepository()
            projects = proj_repo.list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "选择要配置的小说")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)

            window = args.window
            if window is not None and window.lower() == "none":
                window = ""
            max_ch = args.max_chapters
            title = args.title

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
                        print(
                            f"Error: Invalid number of chapters per day: {m!r}",
                            file=sys.stderr,
                        )
                        sys.exit(1)
                t = input("  书名 (留空不变): ").strip()
                if t:
                    title = t
                print()

            if max_ch is not None and (isinstance(max_ch, bool) or max_ch < 1):
                raise ValueError("max_chapters must be a positive integer.")
            if window:
                parse_window(window)

            cfg = SchedulerConfig.load()
            if window and not args.force:
                conflict = _check_pg_window_conflicts(
                    project.project_id,
                    window,
                    projects,
                    cfg.default_window_hours,
                )
                if conflict is not None:
                    _print_conflict_result(conflict)
                    sys.exit(1)

            new_schedule = dict(project.schedule)
            if window is not None:
                new_schedule["preferred_time_window"] = window if window else None
            if max_ch is not None:
                new_schedule["max_chapters_per_day"] = max_ch

            updated = project.model_copy(
                update={
                    "title": title if title is not None else project.title,
                    "schedule": new_schedule,
                }
            )
            with PGPool.transaction() as conn:
                proj_repo.upsert(updated, conn=conn)
                if window is not None and updated.status in ("serializing", "suspended"):
                    now_utc = datetime.now(timezone.utc)
                    local_now = wall_clock(now_utc, cfg.timezone)
                    freq_hours = int(new_schedule.get("frequency_hours", 24) or 24)
                    next_at = compute_next_scheduled(
                        local_now,
                        freq_hours,
                        new_schedule.get("preferred_time_window"),
                    ).astimezone(timezone.utc)
                    queue_repo.upsert(updated.project_id, next_at, conn=conn)

            print(f"Project '{project.project_id}' reconfigured.")
            if title is not None:
                print(f"  title: {title}")
            if window is not None:
                print(f"  window: {window if window else 'None (removed)'}")
            if max_ch is not None:
                print(f"  max chapters/day: {max_ch}")

    # ── run-cycle (P4/P5 orchestrator entrypoint) ───────────────────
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

    # ── status (PG) ─────────────────────────────────────────────────
    elif cmd == "status":
        with _pg_session():
            with PGPool.connection() as conn:
                projects = ProjectRepository().list_all(conn=conn)
                queue_entries = QueueRepository().list_all(conn=conn)
                cfg = SchedulerConfig.load(conn=conn)
        print(_format_pg_status_table(projects, queue_entries, cfg, verbose=args.verbose))

    # ── continue (P4/P5 orchestrator entrypoint) ────────────────────
    elif cmd == "continue":
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

        novels_data: list[dict] = []
        sched = TimeSlottedScheduler(workspace)
        for manifest, proj_dir in sched.discover_projects():
            novels_data.append(
                {
                    "project_id": manifest.project_id,
                    "title": manifest.title,
                    "status": manifest.status,
                    "current_chapter": manifest.progress.get("current_chapter", 0),
                    "total_words": manifest.progress.get("total_published_words", 0),
                }
            )

        serializing = [n for n in novels_data if n["status"] in ("serializing", "suspended")]
        if not serializing:
            print("No serializing novels found.")
            sys.exit(1)

        pid: str | None = None
        if args.pid is not None:
            pid = _resolve_project_selector(
                workspace,
                args.pid,
                lambda: [n["project_id"] for n in serializing],
            )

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

    # ── delete (PG) ─────────────────────────────────────────────────
    elif cmd == "delete":
        with _pg_session():
            proj_repo = ProjectRepository()
            ch_repo = ChapterRepository()
            projects = proj_repo.list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "可删除的小说")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)
            chapters = ch_repo.list_chapters(
                project.project_id,
                published_only=False,
                include_content=False,
            )
            total_words = ch_repo.count_words(project.project_id, published_only=False)

            if not args.force:
                print(f"\n  ═══ 确认删除: {project.title} ({project.project_id}) ═══")
                print(f"  包含: {len(chapters)} 章记录 ({total_words} 字) 及关联记忆、互动、队列数据")
                print("\n  ⚠️  此操作不可撤销！")
                confirm = input("\n  输入 \"DELETE\" 确认: ").strip()
                if confirm != "DELETE":
                    print("  已取消。")
                    return

            deleted = proj_repo.delete(project.project_id)
            if not deleted:
                print(f"Error: Project '{project.project_id}' not found.", file=sys.stderr)
                sys.exit(1)
            print(f"  ✓ 已删除项目: {project.title} ({project.project_id})")

    # ── export (PG read-only Markdown export) ───────────────────────
    elif cmd == "export":
        pid = validate_path_segment(args.project_id, field_name="project_id")
        with _pg_session():
            with PGPool.connection() as conn:
                try:
                    written = export_project_chapters(pid, args.out, conn=conn)
                except LookupError:
                    print(f"Error: Project '{pid}' not found.", file=sys.stderr)
                    sys.exit(1)
        if not written:
            print(f"No published chapters found for project '{pid}'.")
            return
        print(f"Exported {len(written)} chapter(s) to {Path(args.out).resolve()}")

    # ── maintain (P4/P5 orchestrator entrypoint) ────────────────────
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

    # ── serve (stateless FastAPI server backed by DATABASE_URL) ─────
    elif cmd == "serve":
        port = args.port
        host = args.host
        reload_flag = args.reload
        db_status = "configured" if os.environ.get("DATABASE_URL") else "missing"
        print(f"Starting API server on {host}:{port} (DATABASE_URL: {db_status})")
        import uvicorn

        uvicorn.run(
            "ai_novel.api.server:app",
            host=host,
            port=port,
            reload=reload_flag,
            app_dir=str(Path(__file__).resolve().parents[1]),
        )

    # ── run (P4/P5 orchestrator entrypoint) ─────────────────────────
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

    # ── user (PG) ───────────────────────────────────────────────────
    elif cmd == "user":
        from ai_novel.user.models import User
        from ai_novel.user.service import UserService

        sub = args.user_command
        with _pg_session():
            svc = UserService()
            if sub == "create":
                uid = args.user_id or f"u_{uuid.uuid4().hex[:8]}"
                validate_path_segment(uid, field_name="user_id")
                user = User(user_id=uid, nickname=args.nickname)
                svc.store.save_user(user)
                stored = svc.store.get_user(uid) or user
                print(json.dumps(stored.model_dump(mode="json"), indent=2, ensure_ascii=False))
            elif sub == "info":
                validate_path_segment(args.user_id, field_name="user_id")
                user = svc.store.get_user(args.user_id)
                if user is None:
                    print(f"Error: User '{args.user_id}' not found.", file=sys.stderr)
                    sys.exit(1)
                print(json.dumps(user.model_dump(mode="json"), indent=2, ensure_ascii=False))
            elif sub == "get":
                user = svc.get_or_create_user(args.user_id)
                print(json.dumps(user.model_dump(mode="json"), indent=2, ensure_ascii=False))
            elif sub == "progress":
                chapter_seq = args.chapter_seq
                if chapter_seq < 0 or chapter_seq > 1_000_000:
                    raise ValueError("chapter_seq must be between 0 and 1000000")
                project = _require_pg_project_or_exit(args.project_id)
                current_chapter = project.progress.get("current_chapter", 0)
                if chapter_seq > current_chapter:
                    raise ValueError(
                        f"chapter_seq {chapter_seq} exceeds published chapters ({current_chapter})"
                    )
                svc.update_progress(args.user_id, project.project_id, chapter_seq, "", 0)
                prog = svc.get_progress(args.user_id, project.project_id)
                print(
                    json.dumps(
                        prog.model_dump(mode="json") if prog else {},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            elif sub == "interactions":
                validate_path_segment(args.user_id, field_name="user_id")
                interactions = svc.list_interactions(args.user_id)
                print(
                    json.dumps(
                        [i.model_dump(mode="json") for i in interactions],
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            elif sub == "feedback":
                validate_path_segment(args.user_id, field_name="user_id")
                content = " ".join(args.content)
                fb = svc.submit_feedback(args.user_id, content)
                print(json.dumps(fb.model_dump(mode="json"), indent=2, ensure_ascii=False))
            elif sub == "subscribe":
                validate_path_segment(args.user_id, field_name="user_id")
                project = _require_pg_project_or_exit(args.project_id)
                current = svc.get_subscription(args.user_id, project.project_id)
                new_enabled = not current.enabled if current else True
                svc.set_subscription(args.user_id, project.project_id, new_enabled)
                sub_data = svc.get_subscription(args.user_id, project.project_id)
                print(
                    json.dumps(
                        sub_data.model_dump(mode="json") if sub_data else {},
                        indent=2,
                        ensure_ascii=False,
                    )
                )

    # ── interact (PG, except legacy poll create) ────────────────────
    elif cmd == "interact":
        from ai_novel.interact.service import InteractService
        from ai_novel.user.models import UserInteraction
        from ai_novel.user.service import UserService

        sub = args.interact_command
        if sub == "poll" and args.poll_command == "create":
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
                interact = InteractService()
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
            return

        with _pg_session():
            interact = InteractService()
            if sub == "choices":
                project = _require_pg_project_or_exit(args.pid)
                choices = interact.list_plot_choices(project.project_id)
                print(
                    json.dumps(
                        [c.model_dump(mode="json") for c in choices],
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            elif sub == "vote":
                choice_id = validate_path_segment(args.choice_id, field_name="choice_id")
                validate_path_segment(args.user_id, field_name="user_id")
                existing = interact.get_plot_choice(choice_id)
                if existing is None:
                    print("Error: Choice not found.", file=sys.stderr)
                    sys.exit(1)
                choice = interact.vote_plot_choice(args.user_id, choice_id, args.option_id)
                try:
                    voted_option = next(
                        (o for o in choice.options if o.option_id == args.option_id), None
                    )
                    status_text = voted_option.title if voted_option else args.option_id
                    UserService().upsert_interaction(
                        UserInteraction(
                            user_id=args.user_id,
                            interaction_type="plot_choice",
                            project_id=choice.project_id,
                            chapter_seq=choice.chapter_seq,
                            choice_id=choice_id,
                            status=status_text,
                        )
                    )
                except Exception:
                    logger.warning(
                        "recording user interaction failed (choice=%s user=%s)",
                        choice_id,
                        args.user_id,
                        exc_info=True,
                    )
                print("Vote recorded.")
            elif sub == "close":
                choice_id = validate_path_segment(args.choice_id, field_name="choice_id")
                if interact.get_plot_choice(choice_id) is None:
                    print("Error: Choice not found.", file=sys.stderr)
                    sys.exit(1)
                interact.close_plot_choice(choice_id)
                print("Choice closed.")
            elif sub == "polls":
                project = _require_pg_project_or_exit(args.pid)
                polls = interact.list_character_polls(project.project_id)
                print(
                    json.dumps(
                        [p.model_dump(mode="json") for p in polls],
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            elif sub == "heat":
                project = _require_pg_project_or_exit(args.pid)
                ranking = interact.get_heat_ranking(project.project_id)
                print(json.dumps({"ranking": ranking}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
