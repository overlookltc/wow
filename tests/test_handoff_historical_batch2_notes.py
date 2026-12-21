"""Follow-up regression tests for historical review batch 2 notes."""
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from filelock import FileLock

import ai_novel.cli as cli
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator


def _write_project(workspace: Path, project_id: str = "novel_a") -> Path:
    project = workspace / project_id
    project.mkdir(parents=True, exist_ok=True)
    manifest = ProjectManifest(
        project_id=project_id,
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": "02:00-04:00",
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": 0, "total_published_words": 0},
    )
    (project / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return project


# ── 1. remaining CLI lock contention exit codes ─────────────────────────────


@pytest.mark.parametrize("command", ["run-cycle", "schedule"])
def test_run_cycle_and_schedule_locked_exit_nonzero(
    tmp_path, monkeypatch, capsys, command
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_single_cycle",
        lambda self: {"status": "locked", "message": "Another cycle is running"},
    )
    monkeypatch.setattr(sys, "argv", ["ai-novel", command])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "locked" in (captured.out + captured.err).lower()


def test_interactive_cancel_still_returns_zero(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    _write_project(workspace, "novel_a")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "q")
    monkeypatch.setattr(sys, "argv", ["ai-novel", "delete"])
    cli.main()  # q cancellation returns normally (exit code 0)
    capsys.readouterr()

    monkeypatch.setattr("builtins.input", lambda _prompt="": "not-a-number")
    monkeypatch.setattr(sys, "argv", ["ai-novel", "continue"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    capsys.readouterr()


# ── 2. config_project explicit invalid params win over held lock ────────────


def test_config_project_explicit_invalid_params_error_while_scheduler_locked(tmp_path):
    project = _write_project(tmp_path, "novel_a")
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps(
            {"lock_timeout_minutes": 0.001, "cooldown_minutes": 5, "timezone": "UTC"}
        ),
        encoding="utf-8",
    )
    orch = NovelOrchestrator(tmp_path, llm=None)

    lock = FileLock(str(tmp_path / ".scheduler.lock"))
    with lock:
        assert orch.config_project("novel_a", max_chapters_per_day=0)["status"] == "error"
        assert (
            orch.config_project(
                "novel_a", preferred_time_window="bad", force=True
            )["status"]
            == "error"
        )
        # Explicit valid values (including '' to clear) still contend for the lock.
        assert orch.config_project("novel_a", preferred_time_window="")["status"] == "locked"
        assert orch.config_project("novel_a", title="New title")["status"] == "locked"

    saved = ProjectManifest.model_validate_json(
        (project / "manifest.json").read_text(encoding="utf-8")
    )
    assert saved.title == "Book"
    assert saved.schedule["preferred_time_window"] == "02:00-04:00"
    assert saved.schedule["max_chapters_per_day"] == 1


# ── 3. cross-process DB schema initialization lock ──────────────────────────


_INIT_WORKER = """
import os
import sys
import time
from ai_novel.db.schema import init_platform_db, init_project_db

initializer_name, db_path, ready_path, go_path = sys.argv[1:5]
initializers = {"platform": init_platform_db, "project": init_project_db}
with open(ready_path, "w", encoding="utf-8") as handle:
    handle.write("ready")
deadline = time.monotonic() + 20
while not os.path.exists(go_path):
    if time.monotonic() > deadline:
        raise SystemExit("timed out waiting for go signal")
    time.sleep(0.001)
initializers[initializer_name](db_path)
"""


def _run_concurrent_init(tmp_path: Path, initializer: str, db_name: str) -> Path:
    db_path = tmp_path / db_name
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = src + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    go_path = tmp_path / "go.signal"
    ready_paths: list[Path] = []
    procs: list[subprocess.Popen] = []
    for index in range(2):
        ready = tmp_path / f"ready_{index}"
        ready_paths.append(ready)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _INIT_WORKER,
                    initializer,
                    str(db_path),
                    str(ready),
                    str(go_path),
                ],
                cwd=tmp_path,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    results: list[tuple[str, str]] = []
    try:
        deadline = time.monotonic() + 20
        while not all(path.exists() for path in ready_paths):
            if time.monotonic() > deadline:
                raise AssertionError("worker processes did not become ready")
            for proc in procs:
                if proc.poll() is not None:
                    out, err = proc.communicate()
                    raise AssertionError(
                        f"worker exited before go signal: stdout={out}\nstderr={err}"
                    )
            time.sleep(0.01)
        go_path.write_text("go", encoding="utf-8")
        results = [proc.communicate(timeout=20) for proc in procs]
    finally:
        if not go_path.exists():
            go_path.write_text("go", encoding="utf-8")
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
    for proc, (out, err) in zip(procs, results):
        assert proc.returncode == 0, f"stdout={out}\nstderr={err}"
    return db_path


def test_concurrent_multiprocess_platform_db_init_is_idempotent(tmp_path):
    db_path = _run_concurrent_init(tmp_path, "platform", "platform.db")
    assert db_path.with_name(f".{db_path.name}.init.lock").is_file()

    conn = sqlite3.connect(db_path)
    try:
        triggers = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        assert {
            "trg_users_updated_at",
            "trg_reading_progress_updated_at",
            "trg_subscriptions_updated_at",
        } <= triggers
        conn.execute(
            "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                "u1",
                "o1",
                "N",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.execute("UPDATE users SET nickname = 'N2' WHERE user_id = 'u1'")
        conn.commit()
        stamp = conn.execute(
            "SELECT updated_at FROM users WHERE user_id = 'u1'"
        ).fetchone()[0]
    finally:
        conn.close()

    assert stamp.endswith("+00:00")
    assert datetime.fromisoformat(stamp).tzinfo is not None


def test_concurrent_multiprocess_project_db_init_is_idempotent(tmp_path):
    db_path = _run_concurrent_init(tmp_path, "project", "novel.db")
    assert db_path.with_name(f".{db_path.name}.init.lock").is_file()

    conn = sqlite3.connect(db_path)
    try:
        triggers = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        assert "trg_publishing_queue_updated_at" in triggers
        conn.execute(
            "INSERT INTO publishing_queue "
            "(project_id, scheduled_at, status, updated_at) VALUES (?, ?, ?, ?)",
            ("p1", "2026-01-01T00:00:00+00:00", "pending", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            "UPDATE publishing_queue SET status = 'running' WHERE project_id = 'p1'"
        )
        conn.commit()
        stamp = conn.execute(
            "SELECT updated_at FROM publishing_queue WHERE project_id = 'p1'"
        ).fetchone()[0]
    finally:
        conn.close()

    assert stamp.endswith("+00:00")
    assert datetime.fromisoformat(stamp).tzinfo is not None
