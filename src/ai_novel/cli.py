import argparse
import contextvars
import json
import logging
import os
import queue
import re
import sys
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

import psycopg
from dotenv import load_dotenv

from ai_novel.db.chapter_repo import ChapterRepository, export_project_chapters
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository, failure_retry_at
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.utils import DEFAULT_NICKNAME, validate_path_segment

logger = logging.getLogger(__name__)

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class LLMNotConfiguredError(RuntimeError):
    """Raised when a command needs the LLM but its configuration is missing or invalid."""


class LLMServiceError(RuntimeError):
    """The LLM service failed or did not finish in time."""


class LLMOutputTruncatedError(RuntimeError):
    """The model hit its output limit, so the text it returned is incomplete."""


class SimpleLLM:
    """Demo-only fake LLM. Only used when AI_NOVEL_FAKE_LLM=1 is set explicitly."""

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


_DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
_DEFAULT_LLM_MODEL = "deepseek-flash"
# Reasoning models count their thinking against this limit; one call used 53,800 tokens. A reply
# that hits it is lost, and with it the whole chapter if the novelist wrote it.
_LLM_MAX_TOKENS = 96000
# The longest wait for one call, retries included; the slowest so far took 268 s. A stalled call
# would hold the project lock. DeepSeek sends blank lines while it works, so a limit on silence
# alone would never be reached.
_LLM_TIMEOUT_SECONDS = 1200.0
_LLM_CONNECT_TIMEOUT_SECONDS = 30.0
_NORMAL_ENDINGS = {"", "stop", "eos", "eos_token", "end_turn", "stop_sequence"}


def _llm_endpoint() -> tuple[str, str]:
    """Base URL and model from the environment. Any OpenAI-compatible service works."""
    base_url = (os.environ.get("DEEPSEEK_BASE_URL") or "").strip() or _DEFAULT_LLM_BASE_URL
    model = (os.environ.get("DEEPSEEK_MODEL") or "").strip()
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
    except ValueError:
        parts, host = None, None
    if parts is None or parts.scheme not in ("http", "https") or not host:
        raise LLMNotConfiguredError(
            "DEEPSEEK_BASE_URL must be a full URL such as https://api.deepseek.com."
        )
    if not model:
        if host != urlsplit(_DEFAULT_LLM_BASE_URL).hostname:
            raise LLMNotConfiguredError(
                f"DEEPSEEK_BASE_URL points to {host}, but DEEPSEEK_MODEL is not set. "
                "Set it to a model that service offers."
            )
        model = _DEFAULT_LLM_MODEL
    return base_url, model


def _llm_max_tokens() -> int:
    """Output limit from the environment; some services refuse a request above their own cap."""
    raw = (os.environ.get("DEEPSEEK_MAX_TOKENS") or "").strip()
    if not raw:
        return _LLM_MAX_TOKENS
    if not re.fullmatch(r"[1-9][0-9]{3,6}", raw):
        raise LLMNotConfiguredError("DEEPSEEK_MAX_TOKENS must be a whole number from 1000 to 9999999.")
    return int(raw)


def _within(seconds: float, call: Callable[[], Any]) -> Any:
    """Run a blocking call but stop waiting after ``seconds``.

    The abandoned request ends by itself; its thread does not keep the process alive.
    """
    outcome: queue.Queue[tuple[Any, BaseException | None]] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            outcome.put((call(), None))
        except BaseException as e:  # handed to the waiting thread
            outcome.put((None, e))

    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()
    try:
        value, error = outcome.get(timeout=seconds)
    except queue.Empty:
        raise LLMServiceError(f"The LLM service did not finish within {seconds:g} s.") from None
    if error is not None:
        raise error
    return value


def _build_llm():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        if os.environ.get("AI_NOVEL_FAKE_LLM") == "1":
            print(
                "Warning: AI_NOVEL_FAKE_LLM=1 — using demo fake LLM, output is NOT real content.",
                file=sys.stderr,
            )
            return SimpleLLM()
        return MissingLLM()

    base_url, model = _llm_endpoint()
    max_tokens = _llm_max_tokens()
    try:
        from langchain_openai import ChatOpenAI
        from openai import APIError
    except ImportError as e:
        raise LLMNotConfiguredError(
            "langchain-openai is not installed; cannot build the LLM client."
        ) from e

    chat = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.8,
        # ChatOpenAI renames its own max_tokens option to max_completion_tokens, which
        # DeepSeek and many compatible services do not document. Send the common name.
        extra_body={"max_tokens": max_tokens},
        # Connect, read, write, and wait for a free connection.
        timeout=(_LLM_CONNECT_TIMEOUT_SECONDS, _LLM_TIMEOUT_SECONDS, _LLM_CONNECT_TIMEOUT_SECONDS, _LLM_CONNECT_TIMEOUT_SECONDS),
    )

    class LangChainLLM:
        def __init__(self, chat_model):
            self.chat = chat_model

        def invoke(self, prompt: str) -> str:
            try:
                msg = _within(_LLM_TIMEOUT_SECONDS, lambda: self.chat.invoke([("human", prompt)]))
            except APIError as e:
                raise LLMServiceError(f"The LLM service failed: {e}") from e
            reason = str((msg.response_metadata or {}).get("finish_reason") or "").strip().lower()
            if reason == "length":
                raise LLMOutputTruncatedError(
                    f"The model stopped at its output limit (max_tokens={max_tokens}); "
                    "the incomplete text was discarded."
                )
            # Services also report interruptions, such as insufficient_system_resource. Some
            # compatible ones send no reason at all, which says nothing about the text.
            if reason not in _NORMAL_ENDINGS:
                raise LLMOutputTruncatedError(
                    f"The service ended the reply early ({reason}); the incomplete text was discarded."
                )
            return str(msg.content)

        def __call__(self, prompt: str) -> str:
            return self.invoke(prompt)

    return LangChainLLM(chat)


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
    prompt: str = "Choose a novel",
) -> str | None:
    if not projects:
        print("No novels found.")
        sys.exit(1)
    print(f"\n  {prompt}:\n")
    for i, proj in enumerate(projects, 1):
        ch = proj.progress.get("current_chapter", 0)
        print(f"  [{i}] {(proj.title or proj.project_id)[:50]}")
        print(f"       {proj.status} | {ch} chapter{'' if ch == 1 else 's'}")
    print()
    choice = input("  Enter a number (q to quit): ").strip()
    if choice.lower() == "q":
        return None
    _invalid_interactive_choice(choice, len(projects))
    return projects[int(choice) - 1].project_id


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
    today = wall_clock(datetime.now(timezone.utc), tz_name).date()
    lines = [f"Projects ({len(projects)}) — timezone: {tz_name}"]
    for proj in projects:
        ch = proj.progress.get("current_chapter", 0)
        words = proj.progress.get("total_published_words", 0)
        window = proj.schedule.get("preferred_time_window") or "none"
        max_day = proj.schedule.get("max_chapters_per_day", 1)
        q = q_by_pid.get(proj.project_id)
        today_cnt = int(q["chapters_today"] or 0) if q and q.get("today_date") == today else 0
        next_at = "-"
        if q and q.get("scheduled_at"):
            next_at = wall_clock(q["scheduled_at"], tz_name).strftime("%Y-%m-%d %H:%M")
        line = (
            f"  {proj.project_id:<20} {proj.status:<12} ch={ch:<4} words={words:<8} "
            f"win={window:<11} today={today_cnt}/{max_day} next={next_at} | {proj.title}"
        )
        lines.append(line)
        retry_at = failure_retry_at(q) if q else None
        if retry_at is not None:
            retry_local = wall_clock(retry_at, tz_name).strftime("%Y-%m-%d %H:%M")
            reason = (q["last_error"] or "").splitlines()[:1]
            lines.append(
                f"      failed {q['consecutive_failures']}x in a row, "
                f"next try after {retry_local}: {''.join(reason)[:160]}"
            )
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
    p_init.add_argument("--id", dest="project_name", help="name the project ID yourself, such as quiet_librarian")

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

    p_reindex = sub.add_parser("reindex", help="rebuild the semantic index from the published chapters")
    p_reindex.add_argument("pid", nargs="?")
    p_reindex.add_argument("--all", dest="all_projects", action="store_true")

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
    p_user_create.add_argument("--nickname", default=DEFAULT_NICKNAME)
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
    except (LLMNotConfiguredError, LLMServiceError, LLMOutputTruncatedError, InitPhaseError, ProjectAlreadyExists, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except psycopg.Error as e:
        logger.debug("command failed", exc_info=True)
        print(f"Error: database error: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        logger.debug("command failed", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _main():
    args = _build_parser().parse_args(sys.argv[1:])
    cmd = args.command

    # ── init (PG) ───────────────────────────────────────────────────
    if cmd == "init":
        llm = _build_llm()
        with _pg_session():
            orch = NovelOrchestrator(llm)
            if not args.direction:
                if isinstance(llm, MissingLLM):
                    raise LLMNotConfiguredError(
                        "DEEPSEEK_API_KEY is not set; refusing to start the interactive wizard. "
                        "Set the key in .env (or AI_NOVEL_FAKE_LLM=1 for a local demo only)."
                    )
                from ai_novel.cli_wizard import InitWizard

                wizard = InitWizard(llm)
                profile = wizard.run()
                pid, proposal = orch.init_project_with_proposal(profile, args.project_name)
            else:
                direction = " ".join(args.direction)
                pid, proposal = orch.init_project_with_proposal(direction, args.project_name)
        print(f"Initialized project: {pid}")
        print()
        print(proposal)
        print(f"Next step: ai-novel confirm {pid} [--window HH:MM-HH:MM] [--max-chapters N]")

    # ── confirm (PG) ────────────────────────────────────────────────
    elif cmd == "confirm":
        window = args.window
        if window is not None and window.lower() == "none":
            window = None

        with _pg_session():
            projects = ProjectRepository().list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "Choose a novel to confirm")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)
            res = NovelOrchestrator(None).confirm_project(
                project.project_id,
                preferred_time_window=window,
                max_chapters_per_day=args.max_chapters,
                force=args.force,
            )
            status = res.get("status")
            if status == "conflict":
                _print_conflict_result(res)
                sys.exit(1)
            if status == "locked":
                print("Another cycle is running (locked).")
                sys.exit(1)
            if status != "confirmed":
                print(f"Error: {res.get('message', 'Unknown error')}", file=sys.stderr)
                sys.exit(1)

            w = window or "None (no window)"
            print(
                f"Project '{project.project_id}' confirmed — window: {w}, "
                f"max chapters/day: {args.max_chapters}"
            )

    # ── config (PG) ─────────────────────────────────────────────────
    elif cmd == "config":
        with _pg_session():
            projects = ProjectRepository().list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "Choose a novel to configure")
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
                w = input("  Time window (HH:MM-HH:MM, blank to keep, none to remove): ").strip()
                if w:
                    window = "" if w.lower() == "none" else w
                m = input("  Chapters per day (blank to keep): ").strip()
                if m:
                    try:
                        max_ch = int(m)
                    except ValueError:
                        print(
                            f"Error: Invalid number of chapters per day: {m!r}",
                            file=sys.stderr,
                        )
                        sys.exit(1)
                t = input("  Title (blank to keep): ").strip()
                if t:
                    title = t
                print()

            res = NovelOrchestrator(None).config_project(
                project.project_id,
                preferred_time_window=window,
                max_chapters_per_day=max_ch,
                title=title,
                force=args.force,
            )
            status = res.get("status")
            if status == "conflict":
                _print_conflict_result(res)
                sys.exit(1)
            if status == "locked":
                print("Another cycle is running (locked).")
                sys.exit(1)
            if status != "configured":
                print(f"Error: {res.get('message', 'Unknown error')}", file=sys.stderr)
                sys.exit(1)

            print(f"Project '{project.project_id}' reconfigured.")
            if title is not None:
                print(f"  title: {title}")
            if window is not None:
                print(f"  window: {window if window else 'None (removed)'}")
            if max_ch is not None:
                print(f"  max chapters/day: {max_ch}")

    # ── run-cycle / schedule (PG) ───────────────────────────────────
    elif cmd in ("run-cycle", "schedule"):
        llm = _build_llm()
        with _pg_session():
            orch = NovelOrchestrator(llm)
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
            elif result.get("retry_wait"):
                print(
                    "Every in-window project is in cooldown or waiting to retry after a failure "
                    "(see `ai-novel status`; `ai-novel continue <project>` retries now)."
                )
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

    # ── continue (PG) ───────────────────────────────────────────────
    elif cmd == "continue":
        with _pg_session():
            proj_repo = ProjectRepository()
            serializing = proj_repo.list_all(statuses=("serializing", "suspended"))
            if not serializing:
                print("No serializing novels found.")
                sys.exit(1)

            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, serializing)
            else:
                selected = _interactive_select_pg_novel(serializing, "Choose a novel to continue")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)
            llm = _build_llm()
            orch = NovelOrchestrator(llm)
            with PGPool.advisory_lock(f"project:{project.project_id}") as acquired:
                if not acquired:
                    print("Another cycle is running (locked).")
                    sys.exit(1)
                try:
                    manifest = proj_repo.get(project.project_id)
                    if manifest is None or manifest.status not in ("serializing", "suspended"):
                        print(f"Error: Project '{project.project_id}' is not serializing.")
                        sys.exit(1)
                    if orch._scheduler.is_project_daily_complete(manifest):
                        print(f"Project '{project.project_id}' completed daily chapters.")
                        return
                    seq = int(manifest.progress.get("current_chapter", 0) or 0) + 1
                    print(f"\nContinuing {manifest.title} — generating chapter {seq}...")
                    result = orch.run_chapter_for_project(project.project_id, seq)
                    manifest = proj_repo.get(project.project_id)
                    if manifest is not None and manifest.status == "serializing":
                        queue_update = orch.build_queue_update(manifest, seq)
                        orch.final_commit(project.project_id, result, queue_update=queue_update)
                        print(f"Chapter {seq} generated and committed.")
                    else:
                        print(f"Chapter {seq} suspended; not committed.")
                except (ValueError, FileNotFoundError) as e:
                    print(f"Error: {e}", file=sys.stderr)
                    sys.exit(1)

    # ── delete (PG) ─────────────────────────────────────────────────
    elif cmd == "delete":
        with _pg_session():
            proj_repo = ProjectRepository()
            ch_repo = ChapterRepository()
            projects = proj_repo.list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "Choose a novel to delete")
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
                print(f"\n  ═══ Delete {project.title} ({project.project_id})? ═══")
                print(
                    f"  Chapter records: {len(chapters)} ({total_words} words), "
                    "plus all related memory, reader interactions, and queue data"
                )
                print("\n  ⚠️  This cannot be undone!")
                confirm = input("\n  Type \"DELETE\" to confirm: ").strip()
                if confirm != "DELETE":
                    print("  Canceled.")
                    return

            with PGPool.advisory_lock(f"project:{project.project_id}") as acquired:
                if not acquired:
                    print("Another cycle is running (locked).")
                    sys.exit(1)
                deleted = proj_repo.delete(project.project_id)
            if not deleted:
                print(f"Error: Project '{project.project_id}' not found.", file=sys.stderr)
                sys.exit(1)
            print(f"  ✓ Deleted project: {project.title} ({project.project_id})")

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

    # ── maintain (PG) ───────────────────────────────────────────────
    elif cmd == "maintain":
        with _pg_session():
            orch = NovelOrchestrator(None)
            if args.all_projects:
                with PGPool.advisory_lock("maintenance:all") as acquired:
                    if not acquired:
                        print("Another maintenance run is active (locked).")
                        sys.exit(1)
                    print("Running maintenance on all projects...")
                    orch._daily_maintenance()
                    print("Maintenance complete.")
                return

            projects = ProjectRepository().list_all()
            if args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
            else:
                selected = _interactive_select_pg_novel(projects, "Choose a novel to maintain")
                if not selected:
                    return
                pid = selected

            project = _require_pg_project_or_exit(pid)
            with PGPool.advisory_lock(f"project:{project.project_id}") as acquired:
                if not acquired:
                    print("Another cycle is running (locked).")
                    sys.exit(1)
                print(f"Running maintenance for: {project.project_id}")
                orch._daily_maintenance(project.project_id)
                print("Maintenance complete.")

    # ── reindex (PG) ────────────────────────────────────────────────
    elif cmd == "reindex":
        from ai_novel.memory.l3_builder import L3Builder

        with _pg_session():
            projects = ProjectRepository().list_all()
            if args.all_projects:
                targets = [project.project_id for project in projects]
            elif args.pid is not None:
                pid = _resolve_pg_project_selector(args.pid, projects)
                targets = [_require_pg_project_or_exit(pid).project_id]
            else:
                selected = _interactive_select_pg_novel(projects, "Choose a novel to reindex")
                if not selected:
                    return
                targets = [selected]

            failed = 0
            for pid in targets:
                try:
                    with PGPool.advisory_lock(f"project:{pid}") as acquired:
                        if not acquired:
                            raise RuntimeError("another cycle is running (locked)")
                        count = L3Builder(pid).rebuild_published()
                    print(f"Reindexed {pid}: {count} chapter{'' if count == 1 else 's'}.")
                except Exception as e:  # one broken project must not keep the others from their index
                    logger.debug("reindex failed for %s", pid, exc_info=True)
                    print(f"Error: could not reindex {pid}: {e}", file=sys.stderr)
                    failed += 1
        if failed:
            sys.exit(1)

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

    # ── run (PG) ────────────────────────────────────────────────────
    elif cmd == "run":
        with _pg_session():
            project = _require_pg_project_or_exit(args.pid)
            seq = args.chapter_seq
            llm = _build_llm()
            orch = NovelOrchestrator(llm)
            with PGPool.advisory_lock(f"project:{project.project_id}") as acquired:
                if not acquired:
                    print("Another cycle is running (locked).")
                    sys.exit(1)
                try:
                    manifest = ProjectRepository().get(project.project_id)
                    if manifest is None or manifest.status not in ("serializing", "suspended"):
                        print(f"Error: Project '{project.project_id}' is not serializing.")
                        sys.exit(1)
                    if orch._scheduler.is_project_daily_complete(manifest):
                        print(f"Project '{project.project_id}' completed daily chapters.")
                        return
                    result = orch.run_chapter_for_project(project.project_id, seq)
                    manifest = ProjectRepository().get(project.project_id)
                    if manifest is not None and manifest.status == "serializing":
                        queue_update = orch.build_queue_update(manifest, seq)
                        orch.final_commit(project.project_id, result, queue_update=queue_update)
                        print(f"Chapter {seq} generated and committed.")
                    else:
                        print(f"Chapter {seq} suspended; not committed.")
                except (ValueError, FileNotFoundError) as e:
                    print(f"Error: {e}", file=sys.stderr)
                    sys.exit(1)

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
                if not svc.store.create_user(user):
                    print(f"Error: User '{uid}' already exists.", file=sys.stderr)
                    sys.exit(1)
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
                current_chapter = int(project.progress.get("current_chapter", 0) or 0)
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

    # ── interact (PG) ───────────────────────────────────────────────
    elif cmd == "interact":
        from ai_novel.interact.service import InteractService
        from ai_novel.user.models import UserInteraction
        from ai_novel.user.service import UserService

        sub = args.interact_command
        with _pg_session():
            interact = InteractService()
            if sub == "poll" and args.poll_command == "create":
                from ai_novel.orchestrator.scheduler import wall_clock

                projects = ProjectRepository().list_all()
                if args.pid is not None:
                    pid = _resolve_pg_project_selector(args.pid, projects)
                else:
                    selected = _interactive_select_pg_novel(projects, "Choose a novel for the character poll")
                    if not selected:
                        return
                    pid = selected

                project = _require_pg_project_or_exit(pid)
                orch = NovelOrchestrator(None)
                with PGPool.advisory_lock(f"project:{project.project_id}") as acquired:
                    if not acquired:
                        print("Another cycle is running (locked).")
                        sys.exit(1)
                    week_label = wall_clock(
                        datetime.now(timezone.utc), orch._scheduler.config.timezone
                    ).strftime("%Y-W%W")
                    poll = orch._create_character_poll(
                        project.project_id, week_label, interact, replace_existing=True
                    )
                    if poll is None:
                        print(
                            f"Error: failed to create character poll for '{project.project_id}' "
                            "(missing Psycho_Matrix or no named characters).",
                            file=sys.stderr,
                        )
                        sys.exit(1)
                    print(f"Character poll created for: {project.project_id} ({week_label})")
            elif sub == "choices":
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
