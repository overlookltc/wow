"""A cooling project does not block the next in-window project, and status closes SQL."""
import sqlite3
from datetime import datetime, timezone
from unittest.mock import patch

from ai_novel.db.queue_repo import QueueRepository
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


def _project(root, project_id: str) -> None:
    folder = root / project_id
    folder.mkdir()
    manifest = ProjectManifest(
        project_id=project_id,
        status="serializing",
        title=project_id,
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={"frequency_hours": 24, "preferred_time_window": None, "max_chapters_per_day": 1},
        progress={"current_chapter": 0},
    )
    (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def test_run_cycle_skips_project_in_cooldown(tmp_path):
    _project(tmp_path, "novel_a")
    _project(tmp_path, "novel_b")
    repo = QueueRepository(tmp_path / "novel_a" / "novel.db")
    repo.upsert("novel_a", datetime.now(timezone.utc))
    conn = sqlite3.connect(tmp_path / "novel_a" / "novel.db")
    conn.execute(
        "UPDATE publishing_queue SET last_run_at = ? WHERE project_id = ?",
        (datetime.now(timezone.utc).isoformat(), "novel_a"),
    )
    conn.commit()
    conn.close()

    with patch(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_chapter_for_project",
        side_effect=RuntimeError("stop"),
    ):
        result = TimeSlottedScheduler(tmp_path).run_cycle(None)

    assert result["status"] != "cooldown"
    assert result["project_id"] == "novel_b"


def test_status_table_closes_sqlite_connections(tmp_path):
    _project(tmp_path, "novel_a")
    QueueRepository(tmp_path / "novel_a" / "novel.db")
    platform = tmp_path / "platform.db"
    setup = sqlite3.connect(platform)
    setup.execute("CREATE TABLE plot_votes (choice_id TEXT)")
    setup.execute("CREATE TABLE character_votes (poll_id TEXT)")
    setup.commit()
    setup.close()

    opened: list[tuple[str, sqlite3.Connection]] = []
    real_connect = sqlite3.connect

    def track(path, *args, **kwargs):
        conn = real_connect(path, *args, **kwargs)
        opened.append((str(path), conn))
        return conn

    with patch("sqlite3.connect", track):
        TimeSlottedScheduler(tmp_path).get_status_table()

    def still_open(rows: list[tuple[str, sqlite3.Connection]]) -> list[tuple[str, sqlite3.Connection]]:
        live = []
        for path, conn in rows:
            try:
                conn.execute("SELECT 1")
            except sqlite3.ProgrammingError:
                continue
            live.append((path, conn))
        return live

    live = still_open(opened)
    novel_open = [path for path, _conn in live if path.endswith("novel.db")]
    platform_open = [path for path, _conn in live if path.endswith("platform.db")]
    # The queue keeps one pooled novel.db connection. The status query must not leave more.
    assert len(novel_open) <= 1
    assert platform_open == []
