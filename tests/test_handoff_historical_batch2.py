"""Regression tests for historical review batch 2."""
import json
import sqlite3
import stat
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock

from ai_novel.db.connection import DBManager
from ai_novel.db.schema import init_platform_db, init_project_db
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ChapterState, ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


def _manifest(project_id: str, **overrides) -> ProjectManifest:
    data = dict(
        project_id=project_id,
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": 0, "total_published_words": 0},
    )
    data.update(overrides)
    return ProjectManifest(**data)


def _write_project(root: Path, manifest: ProjectManifest) -> Path:
    project = root / manifest.project_id
    project.mkdir(parents=True, exist_ok=True)
    (project / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return project


# ── 1. schema init concurrency + timestamp normalization ────────────────────


@pytest.mark.parametrize("initializer", [init_platform_db, init_project_db])
def test_concurrent_db_initialization_same_path_does_not_raise(tmp_path, initializer):
    db_path = tmp_path / "concurrent.db"
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def worker():
        barrier.wait()
        try:
            initializer(db_path)
        except BaseException as exc:  # pragma: no cover - assertion reports details
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    assert errors == []


def _assert_aware_utc(value: str) -> None:
    assert value.endswith("+00:00"), value
    assert datetime.fromisoformat(value).tzinfo is not None


def test_platform_schema_normalizes_legacy_naive_timestamps_and_triggers_are_aware(tmp_path):
    db_path = tmp_path / "platform.db"
    init_platform_db(db_path)
    DBManager.close_all()

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("u_naive", "o1", "N", "2026-01-01T00:00:00+00:00", "2026-01-02 03:04:05"),
    )
    conn.execute(
        "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("u_aware", "o2", "A", "2026-01-01T00:00:00+00:00", "2026-02-03T04:05:06+00:00"),
    )
    conn.execute(
        "INSERT INTO reading_progress (user_id, project_id, chapter_seq, last_read_at) VALUES (?, ?, ?, ?)",
        ("u_naive", "book", 2, "2026-01-02 03:04:05"),
    )
    conn.execute(
        "INSERT INTO reading_progress (user_id, project_id, chapter_seq, last_read_at) VALUES (?, ?, ?, ?)",
        ("u_aware", "book", 2, "2026-02-03T04:05:06+00:00"),
    )
    conn.execute(
        "INSERT INTO subscriptions (user_id, project_id, enabled, updated_at) VALUES (?, ?, ?, ?)",
        ("u_naive", "book", 1, "2026-01-02 03:04:05"),
    )
    conn.commit()
    conn.close()

    # Cache was cleared by close_all(); re-init runs the migration.
    init_platform_db(db_path)
    DBManager.close_all()

    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT updated_at FROM users WHERE user_id='u_naive'").fetchone()
    assert row[0] == "2026-01-02T03:04:05.000+00:00"
    row = conn.execute("SELECT updated_at FROM users WHERE user_id='u_aware'").fetchone()
    assert row[0] == "2026-02-03T04:05:06+00:00"
    row = conn.execute(
        "SELECT last_read_at FROM reading_progress WHERE user_id='u_naive' AND project_id='book'"
    ).fetchone()
    assert row[0] == "2026-01-02T03:04:05.000+00:00"
    row = conn.execute(
        "SELECT last_read_at FROM reading_progress WHERE user_id='u_aware' AND project_id='book'"
    ).fetchone()
    assert row[0] == "2026-02-03T04:05:06+00:00"
    row = conn.execute(
        "SELECT updated_at FROM subscriptions WHERE user_id='u_naive' AND project_id='book'"
    ).fetchone()
    assert row[0] == "2026-01-02T03:04:05.000+00:00"

    # Triggers continue to stamp timezone-aware UTC values.
    conn.execute("UPDATE users SET nickname='N2' WHERE user_id='u_naive'")
    conn.execute("UPDATE reading_progress SET percent=50 WHERE user_id='u_naive' AND project_id='book'")
    conn.execute("UPDATE subscriptions SET enabled=0 WHERE user_id='u_naive' AND project_id='book'")
    conn.commit()
    _assert_aware_utc(conn.execute("SELECT updated_at FROM users WHERE user_id='u_naive'").fetchone()[0])
    _assert_aware_utc(
        conn.execute(
            "SELECT last_read_at FROM reading_progress WHERE user_id='u_naive' AND project_id='book'"
        ).fetchone()[0]
    )
    _assert_aware_utc(
        conn.execute(
            "SELECT updated_at FROM subscriptions WHERE user_id='u_naive' AND project_id='book'"
        ).fetchone()[0]
    )
    conn.close()


def test_project_schema_normalizes_legacy_naive_timestamps_and_trigger_is_aware(tmp_path):
    db_path = tmp_path / "novel.db"
    init_project_db(db_path)
    DBManager.close_all()

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at) VALUES (?, ?, ?, ?)",
        ("book", "2026-01-01T00:00:00+00:00", "pending", "2026-01-02 03:04:05"),
    )
    conn.commit()
    conn.close()

    init_project_db(db_path)
    DBManager.close_all()

    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT updated_at FROM publishing_queue WHERE project_id='book'"
    ).fetchone()[0] == "2026-01-02T03:04:05.000+00:00"
    conn.execute("UPDATE publishing_queue SET status='running' WHERE project_id='book'")
    conn.commit()
    _assert_aware_utc(
        conn.execute(
            "SELECT updated_at FROM publishing_queue WHERE project_id='book'"
        ).fetchone()[0]
    )
    conn.close()


# ── 3. config_project derives defaults under the lock ───────────────────────


def test_config_project_defaults_use_locked_re_read_manifest(tmp_path, monkeypatch):
    project = _write_project(
        tmp_path,
        _manifest(
            "novel_a",
            schedule={
                "frequency_hours": 24,
                "preferred_time_window": "02:00-04:00",
                "max_chapters_per_day": 1,
            },
            progress={"current_chapter": 5},
        ),
    )
    original_read = Path.read_text
    mutated = {"done": False}

    def read_then_mutate(self, *args, **kwargs):
        text = original_read(self, *args, **kwargs)
        if self.name == "manifest.json" and not mutated["done"]:
            mutated["done"] = True
            data = json.loads(text)
            data["schedule"]["preferred_time_window"] = "05:00-06:00"
            data["schedule"]["max_chapters_per_day"] = 3
            self.write_text(json.dumps(data), encoding="utf-8")
        return text

    monkeypatch.setattr(Path, "read_text", read_then_mutate)
    orch = NovelOrchestrator(tmp_path, llm=None)
    result = orch.config_project("novel_a", title="New title")
    assert result["status"] == "configured"

    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved.title == "New title"
    assert saved.schedule["preferred_time_window"] == "05:00-06:00"
    assert saved.schedule["max_chapters_per_day"] == 3
    assert saved.progress["current_chapter"] == 5

    # Explicit '' still removes the window; None max keeps the latest value.
    result = orch.config_project("novel_a", preferred_time_window="")
    assert result["status"] == "configured"
    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved.schedule["preferred_time_window"] is None
    assert saved.schedule["max_chapters_per_day"] == 3

    result = orch.config_project("novel_a", max_chapters_per_day=5)
    assert result["status"] == "configured"
    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved.schedule["max_chapters_per_day"] == 5


# ── 4. maintain and poll create take the scheduler lock ─────────────────────


def test_maintain_and_poll_create_respect_scheduler_lock(tmp_path, monkeypatch, capsys):
    workspace = tmp_path
    project = _write_project(workspace, _manifest("novel_a"))
    l2_dir = project / "l2_nusg"
    l2_dir.mkdir()
    (l2_dir / "Psycho_Matrix.json").write_text(
        json.dumps({
            "ams_version": "1.0",
            "agent_id": "character-psychologist",
            "module_name": "Psycho_Matrix",
            "module_type": "L2_GLOBAL_STATE",
            "updated_by": "init",
            "payload": {"protagonist": {"name": "Lin", "role": "主角"}, "supporting": []},
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    interact = InteractService(project)
    interact.create_character_poll(
        "novel_a",
        "2026-W01",
        "Who?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )
    expired = interact.create_plot_choice(
        "novel_a",
        1,
        "CH_001",
        "Q?",
        "",
        [PlotOption(option_id="a", label="A", title="A", description="", hint="")],
        deadline=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )

    (workspace / "scheduler_config.json").write_text(
        json.dumps({"lock_timeout_minutes": 0.001, "cooldown_minutes": 5, "timezone": "UTC"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    from ai_novel.cli import main

    lock = FileLock(str(workspace / ".scheduler.lock"))
    with lock:
        for argv in (
            ["ai-novel", "maintain", "novel_a"],
            ["ai-novel", "maintain", "--all"],
            ["ai-novel", "interact", "poll", "create", "novel_a"],
        ):
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1
            captured = capsys.readouterr()
            assert "locked" in (captured.out + captured.err).lower()

    assert len(InteractService(project).list_character_polls("novel_a")) == 1
    assert InteractService(project).get_plot_choice(expired.choice_id).status == "active"


# ── 5. path safety in orchestrator and scheduler ────────────────────────────


def test_orchestrator_rejects_unsafe_project_ids_and_symlink_escape(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text(
        _manifest("outside", progress={"current_chapter": 99}).model_dump_json(indent=2),
        encoding="utf-8",
    )
    (workspace / "link").symlink_to(outside, target_is_directory=True)

    platform_db = workspace / "platform.db"
    init_platform_db(platform_db)
    conn = sqlite3.connect(platform_db)
    for i in range(10):
        uid = f"u{i}"
        conn.execute(
            "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (uid, uid, uid, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (?, ?, ?)",
            (uid, "../outside", 10),
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
            (uid, "choice_escape", "opt_a", "../outside"),
        )
    conn.commit()
    conn.close()

    orch = NovelOrchestrator(workspace, llm=None)
    state = ChapterState(project_id="x", chapter_seq=1)
    bad_ids = ["../outside", "/tmp/outside", "sub/proj", "..", "link"]
    for pid in bad_ids:
        with pytest.raises(ValueError):
            orch.run_chapter_for_project(pid, 1)
        with pytest.raises(ValueError):
            orch.record_manual_chapter(pid)
        with pytest.raises(ValueError):
            orch.final_commit(pid, {})
        with pytest.raises(ValueError):
            orch._apply_reader_decisions(pid, 2, ChapterState(project_id=pid, chapter_seq=2))
        with pytest.raises(ValueError):
            orch._auto_create_interactions(pid, 1, state)
        with pytest.raises(ValueError):
            orch._next_generation_time(pid)
        with pytest.raises(ValueError):
            orch._daily_maintenance(pid)
        assert orch.config_project(pid)["status"] == "error"
        assert orch.confirm_project(pid)["status"] == "error"

    # Invalid manifest path must fail closed to published=0 (so the 10 votes weigh 0).
    effective, winner = orch._resolve_plot_choice(
        SimpleNamespace(choice_id="choice_escape", project_id="../outside")
    )
    assert (effective, winner) == (False, None)

    orch._daily_maintenance()
    assert not (outside / "novel.db").exists()


def test_scheduler_skips_mismatched_and_unsafe_manifest_project_ids(tmp_path, caplog):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text(
        _manifest("outside").model_dump_json(indent=2), encoding="utf-8"
    )

    escape = workspace / "escape"
    escape.mkdir()
    (escape / "manifest.json").write_text(
        _manifest("../outside").model_dump_json(indent=2), encoding="utf-8"
    )
    mismatch = workspace / "folder_a"
    mismatch.mkdir()
    (mismatch / "manifest.json").write_text(
        _manifest("other_name").model_dump_json(indent=2), encoding="utf-8"
    )
    (workspace / "link").symlink_to(outside, target_is_directory=True)

    sched = TimeSlottedScheduler(workspace)
    with caplog.at_level("WARNING"):
        assert sched.discover_projects() == []
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "does not match" in messages
    assert "invalid manifest.project_id" in messages or "unsafe" in messages

    evil = _manifest("../outside")
    with pytest.raises(ValueError):
        sched.is_project_daily_complete(evil)
    assert not (outside / "novel.db").exists()

    mismatch_manifest = _manifest("other_name")
    with pytest.raises(ValueError):
        sched.is_project_daily_complete(mismatch_manifest, proj_dir=mismatch)
    assert not (workspace / "other_name" / "novel.db").exists()
    assert not (mismatch / "novel.db").exists()

    with caplog.at_level("WARNING"):
        result = sched.run_cycle(None)
    assert result["status"] == "error"
    assert "invalid manifest" in result["message"]
    invalid = sched.invalid_manifest_ids()
    assert {"escape", "folder_a"}.issubset(set(invalid))
    assert not (outside / "novel.db").exists()
    assert not (workspace / "other_name").exists()


# ── 6. delete --force accepts flag before or after pid ──────────────────────


@pytest.mark.parametrize(
    "args",
    [["--force", "novel_a"], ["novel_a", "--force"]],
)
def test_delete_force_before_or_after_pid_skips_input(tmp_path, monkeypatch, args):
    workspace = tmp_path / "workspace"
    project = _write_project(workspace, _manifest("novel_a"))
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")

    def no_input(*_args, **_kwargs):
        raise AssertionError("delete --force should not read input")

    monkeypatch.setattr("builtins.input", no_input)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "delete", *args])
    from ai_novel.cli import main

    main()
    assert not project.exists()


# ── 7. remaining CLI error exit codes ───────────────────────────────────────


def test_remaining_cli_error_branches_exit_nonzero(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    from ai_novel.cli import main

    commands = [
        ["ai-novel", "config", "99"],
        ["ai-novel", "config", "ghost"],
        ["ai-novel", "maintain", "99"],
        ["ai-novel", "maintain", "ghost"],
        ["ai-novel", "interact", "choices", "ghost"],
        ["ai-novel", "interact", "polls", "ghost"],
        ["ai-novel", "interact", "heat", "ghost"],
        ["ai-novel", "interact", "poll", "create", "ghost"],
        ["ai-novel", "interact", "vote", "u1", "missing_choice", "a"],
        ["ai-novel", "interact", "close", "missing_choice"],
    ]
    for argv in commands:
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1, argv
        capsys.readouterr()


# ── 8. setup script permissions ─────────────────────────────────────────────


def test_setup_local_prod_env_script_always_creates_600_env(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    source_script = repo_root / "scripts" / "setup_local_prod_env.sh"
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    script = root / "scripts" / source_script.name
    script.write_text(source_script.read_text(encoding="utf-8"), encoding="utf-8")
    (root / ".env").write_text(
        "DEEPSEEK_API_KEY=sk-test123\nDEEPSEEK_MODEL=deepseek-flash\n", encoding="utf-8"
    )

    subprocess.run(["bash", str(script)], cwd=root, check=True, capture_output=True, text=True)
    env_file = root / ".env.prod.local"
    assert env_file.exists()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "DEEPSEEK_API_KEY=sk-test123" in env_file.read_text(encoding="utf-8")

    # Existing skip branch also tightens loosened permissions.
    env_file.chmod(0o644)
    result = subprocess.run(
        ["bash", str(script)], cwd=root, check=True, capture_output=True, text=True
    )
    assert "SKIP" in result.stdout
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    # Existing file that needs regeneration is tightened before writing.
    env_file.write_text("DEEPSEEK_API_KEY=\n", encoding="utf-8")
    env_file.chmod(0o644)
    subprocess.run(["bash", str(script)], cwd=root, check=True, capture_output=True, text=True)
    assert "DEEPSEEK_API_KEY=sk-test123" in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
