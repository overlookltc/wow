import logging
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from ai_novel.orchestrator.app import NovelOrchestrator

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
        print(f"Error: Project '{project_id}' not found.")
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


def _acquire_scheduler_lock(orch: NovelOrchestrator):
    from filelock import FileLock, Timeout

    lock = FileLock(str(orch._scheduler._lock_path))
    try:
        lock.acquire(timeout=orch._scheduler.config.lock_timeout_seconds)
    except Timeout:
        print("Another cycle is running (locked).")
        return None
    return lock


def _parse_cli_args(argv: list[str]) -> dict[str, str]:
    """Parse --key value pairs from CLI args, returning a dict."""
    kwargs: dict[str, str] = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            kwargs[argv[i][2:]] = argv[i + 1]
            i += 2
        elif argv[i].startswith("--"):
            # flag without value (e.g. --force)
            kwargs[argv[i][2:]] = "true"
            i += 1
        else:
            i += 1
    return kwargs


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
    try:
        idx = int(choice)
        if 1 <= idx <= len(novels):
            return novels[idx - 1][0]
    except ValueError:
        pass
    print("Invalid selection.")
    return None


def main():
    # Load .env only when the CLI actually runs — importing this module must not
    # mutate the process environment (tests import it).
    load_dotenv(_ENV_FILE)
    from ai_novel.orchestrator.init_phase import InitPhaseError
    from ai_novel.orchestrator.app import ProjectAlreadyExists
    try:
        _main()
    except (LLMNotConfiguredError, InitPhaseError, ProjectAlreadyExists, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _main():
    workspace = Path(os.environ.get("AI_NOVEL_WORKSPACE") or "workspace").resolve()
    llm = _build_llm()
    orch = NovelOrchestrator(workspace, llm)

    if len(sys.argv) < 2:
        print("Usage: ai-novel <init|confirm|config|continue|maintain|delete|serve|run-cycle|schedule|status|run|interact> [args...]")
        return

    cmd = sys.argv[1]

    # ── init ────────────────────────────────────────────────────────
    if cmd == "init":
        if len(sys.argv) >= 3:
            direction = " ".join(sys.argv[2:])
            pid = orch.init_project(direction)
        else:
            from ai_novel.cli_wizard import InitWizard
            wizard = InitWizard(llm)
            profile = wizard.run()
            pid = orch.init_project(profile)
        print(f"Initialized project: {pid}")
        print(f"Workspace: {workspace}")
        print(f"Review proposal: {pid}/project_proposal.md")
        print(f"Next step: ai-novel confirm {pid} [--window HH:MM-HH:MM] [--max-chapters N]")

    # ── confirm (interactive if no args) ─────────────────────────────
    elif cmd == "confirm":
        pid: str | None = None
        arg_start = 0
        if len(sys.argv) >= 3 and not sys.argv[2].startswith("--"):
            arg = sys.argv[2]
            try:
                idx = int(arg)
                from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
                novels = [manifest for manifest, _proj in TimeSlottedScheduler(workspace).discover_projects()]
                if 1 <= idx <= len(novels):
                    pid = novels[idx - 1].project_id
                else:
                    print(f"Invalid index: {idx} (valid: 1-{len(novels)})")
                    sys.exit(1)
            except ValueError:
                pid = arg
                if _resolve_project_dir(workspace, pid) is None:
                    sys.exit(1)
            arg_start = 3

        if pid is None:
            pid = _interactive_select_novel(workspace, "选择要确认的小说")
            if not pid:
                return
            arg_start = 2

        kwargs = _parse_cli_args(sys.argv[arg_start:])
        window = kwargs.get("window")
        if window and window.lower() == "none":
            window = None  # no window constraint
        max_ch = int(kwargs.get("max-chapters", "1"))
        force = kwargs.get("force") == "true"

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
        from ai_novel.models import ProjectManifest
        from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

        pid: str | None = None

        if len(sys.argv) >= 3:
            arg = sys.argv[2]
            if not arg.startswith("--"):
                try:
                    idx = int(arg)
                    sched = TimeSlottedScheduler(workspace)
                    novels = [m for m, _ in sched.discover_projects()]
                    if 1 <= idx <= len(novels):
                        pid = novels[idx - 1].project_id
                    else:
                        print(f"Invalid index: {idx} (valid: 1-{len(novels)})")
                        sys.exit(1)
                except ValueError:
                    pid = arg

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
            try:
                idx = int(choice)
                if 1 <= idx <= len(novels_list):
                    pid = novels_list[idx - 1][0]
                else:
                    print("Invalid selection.")
                    return
            except ValueError:
                print("Invalid input.")
                return

        if _resolve_project_dir(workspace, pid) is None:
            sys.exit(1)

        # parse remaining args
        arg_start = 3 if (len(sys.argv) >= 3 and not sys.argv[2].startswith("--")) else 2
        kwargs = _parse_cli_args(sys.argv[arg_start:])
        window = kwargs.get("window")
        if window is not None and window.lower() == "none":
            window = ""
        max_ch = int(kwargs["max-chapters"]) if "max-chapters" in kwargs else None
        title = kwargs.get("title")
        force = kwargs.get("force") == "true"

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
                    print(f"  Invalid number: {m}")
            t = input("  书名 (留空不变): ").strip()
            if t:
                title = t
            print()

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
        kwargs = _parse_cli_args(sys.argv[2:])
        verbose = kwargs.get("verbose") == "true"
        sched = TimeSlottedScheduler(workspace)
        invalid = sched.invalid_manifest_ids()
        if invalid:
            print(f"Error: invalid manifest: {', '.join(invalid)}")
            sys.exit(1)
        print(sched.get_status_table(verbose=verbose))

    # ── continue (auto-detect next chapter, interactive if no args) ──
    elif cmd == "continue":
        from ai_novel.models import ProjectManifest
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
        if len(sys.argv) >= 3:
            arg = sys.argv[2]
            # try numeric index
            try:
                idx = int(arg)
                if 1 <= idx <= len(serializing):
                    pid = serializing[idx - 1]["project_id"]
                else:
                    print(f"Invalid index: {idx} (valid: 1-{len(serializing)})")
                    sys.exit(1)
            except ValueError:
                # try project_id
                pid = arg
                if _resolve_project_dir(workspace, pid) is None:
                    sys.exit(1)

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
            try:
                idx = int(choice)
                if 1 <= idx <= len(serializing):
                    pid = serializing[idx - 1]["project_id"]
                else:
                    print("Invalid selection.")
                    return
            except ValueError:
                print("Invalid input.")
                return

        # generate chapter
        project_dir = _resolve_project_dir(workspace, pid)
        if project_dir is None:
            sys.exit(1)
        manifest_path = project_dir / "manifest.json"
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            manifest = ProjectManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if manifest.status not in ("serializing", "suspended"):
                print(f"Error: Project '{pid}' is not serializing.")
                sys.exit(1)
            if orch._scheduler.is_project_daily_complete(manifest, proj_dir=project_dir):
                print(f"Project '{pid}' completed daily chapters.")
                return
            seq = manifest.progress.get("current_chapter", 0) + 1
            print(f"\nContinuing {manifest.title} — generating chapter {seq}...")
            result = orch.run_chapter_for_project(pid, seq)
            manifest = ProjectManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if manifest.status == "serializing":
                orch.final_commit(pid, result)
                orch.record_manual_chapter(pid)
                print(f"Chapter {seq} generated and committed.")
            else:
                print(f"Chapter {seq} suspended; not committed.")
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            lock.release()

    # ── delete (interactive, with confirmation) ─────────────────────
    elif cmd == "delete":
        from ai_novel.models import ProjectManifest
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

        force = False
        positionals: list[str] = []
        args = sys.argv[2:]
        i = 0
        while i < len(args):
            arg = args[i]
            if arg == "--force":
                force = True
                i += 1
            elif arg.startswith("--"):
                i += 1
                if i < len(args) and not args[i].startswith("--"):
                    i += 1
            else:
                positionals.append(arg)
                i += 1

        pid: str | None = None
        has_pos_arg = bool(positionals)
        numeric_out_of_range = False
        if has_pos_arg:
            arg = positionals[0]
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
            try:
                idx = int(choice)
                if 1 <= idx <= len(all_novels):
                    novel = all_novels[idx - 1]
                    pid = novel["project_id"]
                else:
                    print("Invalid selection.")
                    return
            except ValueError:
                print("Invalid input.")
                return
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
        if len(sys.argv) >= 3 and sys.argv[2] == "--all":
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
        if len(sys.argv) >= 3 and not sys.argv[2].startswith("--"):
            arg = sys.argv[2]
            try:
                idx = int(arg)
                from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
                novels = [m for m, _ in TimeSlottedScheduler(workspace).discover_projects()]
                if 1 <= idx <= len(novels):
                    pid = novels[idx - 1].project_id
                else:
                    print(f"Invalid index: {idx} (valid: 1-{len(novels)})")
                    sys.exit(1)
            except ValueError:
                pid = arg

        if pid is None:
            pid = _interactive_select_novel(workspace, "选择要维护的小说")
            if not pid:
                return

        if _resolve_project_dir(workspace, pid) is None:
            sys.exit(1)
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
        kwargs = _parse_cli_args(sys.argv[2:])
        port = int(kwargs.get("port", "8001"))
        host = kwargs.get("host", "127.0.0.1")
        reload_flag = kwargs.get("reload") == "true"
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
    elif cmd == "run" and len(sys.argv) >= 4:
        pid = sys.argv[2]
        try:
            seq = int(sys.argv[3])
        except ValueError:
            print(f"Error: invalid chapter_seq: {sys.argv[3]}", file=sys.stderr)
            sys.exit(1)
        project_dir = _resolve_project_dir(workspace, pid)
        if project_dir is None:
            sys.exit(1)
        from ai_novel.models import ProjectManifest
        lock = _acquire_scheduler_lock(orch)
        if lock is None:
            sys.exit(1)
        try:
            manifest = ProjectManifest.model_validate_json((project_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.status not in ("serializing", "suspended"):
                print(f"Error: Project '{pid}' is not serializing.")
                sys.exit(1)
            if orch._scheduler.is_project_daily_complete(manifest, proj_dir=project_dir):
                print(f"Project '{pid}' completed daily chapters.")
                return
            result = orch.run_chapter_for_project(pid, seq)
            manifest = ProjectManifest.model_validate_json((project_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.status == "serializing":
                orch.final_commit(pid, result)
                orch.record_manual_chapter(pid)
                print(f"Chapter {seq} generated and committed.")
            else:
                print(f"Chapter {seq} suspended; not committed.")
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        finally:
            lock.release()

    # ── user ────────────────────────────────────────────────────────
    elif cmd == "user" and len(sys.argv) >= 3:
        sub = sys.argv[2]
        if sub == "get" and len(sys.argv) >= 4:
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            user = svc.get_or_create_user(sys.argv[3])
            print(json.dumps(user.model_dump(mode="json"), indent=2, ensure_ascii=False))
        elif sub == "progress" and len(sys.argv) >= 5:
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            chapter_seq = int(sys.argv[5]) if len(sys.argv) >= 6 else 0
            project_id = _canonical_cli_project_id(workspace, sys.argv[4])
            svc.update_progress(sys.argv[3], project_id, chapter_seq, "", 0)
            prog = svc.get_progress(sys.argv[3], project_id)
            if prog:
                print(json.dumps(prog.model_dump(mode="json"), indent=2, ensure_ascii=False))
            else:
                print(json.dumps({}, indent=2))
        elif sub == "interactions" and len(sys.argv) >= 4:
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            interactions = svc.list_interactions(sys.argv[3])
            print(json.dumps([i.model_dump(mode="json") for i in interactions], indent=2, ensure_ascii=False))
        elif sub == "feedback" and len(sys.argv) >= 5:
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            content = " ".join(sys.argv[4:])
            fb = svc.submit_feedback(sys.argv[3], content)
            print(json.dumps(fb.model_dump(mode="json"), indent=2, ensure_ascii=False))
        elif sub == "subscribe" and len(sys.argv) >= 5:
            from ai_novel.user.service import UserService
            svc = UserService(workspace)
            project_id = _canonical_cli_project_id(workspace, sys.argv[4])
            current = svc.get_subscription(sys.argv[3], project_id)
            new_enabled = not current.enabled if current else True
            svc.set_subscription(sys.argv[3], project_id, new_enabled)
            sub_data = svc.get_subscription(sys.argv[3], project_id)
            if sub_data:
                print(json.dumps(sub_data.model_dump(mode="json"), indent=2, ensure_ascii=False))
            else:
                print(json.dumps({}, indent=2))
        else:
            print("Unknown user command or missing arguments.")

    # ── interact ────────────────────────────────────────────────────
    elif cmd == "interact" and len(sys.argv) >= 3:
        sub = sys.argv[2]
        if sub == "choices" and len(sys.argv) >= 4:
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, sys.argv[3])
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            interact = InteractService(project_dir)
            choices = interact.list_plot_choices(canonical_id)
            print(json.dumps([c.model_dump(mode="json") for c in choices], indent=2, ensure_ascii=False))
        elif sub == "vote" and len(sys.argv) >= 6:
            from ai_novel.interact.service import InteractService
            choice_id = sys.argv[4]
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
                interact.vote_plot_choice(sys.argv[3], choice_id, sys.argv[5])
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                sys.exit(1)
            print("Vote recorded.")
        elif sub == "close" and len(sys.argv) >= 4:
            from ai_novel.interact.service import InteractService
            choice_id = sys.argv[3]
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
        elif sub == "polls" and len(sys.argv) >= 4:
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, sys.argv[3])
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            interact = InteractService(project_dir)
            polls = interact.list_character_polls(canonical_id)
            print(json.dumps([p.model_dump(mode="json") for p in polls], indent=2, ensure_ascii=False))
        elif sub == "heat" and len(sys.argv) >= 4:
            from ai_novel.interact.service import InteractService
            located = _resolve_project_location(workspace, sys.argv[3])
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            interact = InteractService(project_dir)
            ranking = interact.get_heat_ranking(canonical_id)
            print(json.dumps({"ranking": ranking}, indent=2, ensure_ascii=False))
        elif sub == "poll" and len(sys.argv) > 3 and sys.argv[3] == "create":
            from ai_novel.interact.service import InteractService
            pid: str | None = None
            if len(sys.argv) >= 5 and not sys.argv[4].startswith("--"):
                arg = sys.argv[4]
                try:
                    idx = int(arg)
                    from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
                    novels = [m for m, _ in TimeSlottedScheduler(workspace).discover_projects()]
                    if 1 <= idx <= len(novels):
                        pid = novels[idx - 1].project_id
                    else:
                        print(f"Invalid index: {idx} (valid: 1-{len(novels)})")
                        sys.exit(1)
                except ValueError:
                    pid = arg

            if pid is None:
                pid = _interactive_select_novel(workspace, "选择要创建角色投票的小说")
                if not pid:
                    return

            from datetime import datetime, timezone
            from ai_novel.orchestrator.scheduler import wall_clock
            located = _resolve_project_location(workspace, pid)
            if located is None:
                sys.exit(1)
            project_dir, canonical_id = located
            lock = _acquire_scheduler_lock(orch)
            if lock is None:
                sys.exit(1)
            try:
                interact = InteractService(project_dir)
                week_label = wall_clock(
                    datetime.now(timezone.utc), orch._scheduler.config.timezone
                ).strftime("%Y-W%W")
                orch._create_character_poll(project_dir, canonical_id, week_label, interact)
                print(f"Character poll created for: {canonical_id} ({week_label})")
            finally:
                lock.release()
        else:
            print("Unknown interact command or missing arguments.")
    else:
        print("Unknown command or missing arguments.")


if __name__ == "__main__":
    main()
