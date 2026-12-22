"""Stage P3-2 behavioral tests for stateless PG CLI commands and ``ai-novel export``."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_novel import cli
from ai_novel.db.chapter_repo import ChapterRecord, ChapterRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.utils import parse_frontmatter


def _run_cli(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["ai-novel", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
        return 0 if code is None else int(code)
    return 0


def _seed_project(
    project_id: str,
    *,
    title: str = "云端纪事",
    status: str = "init",
    current_chapter: int = 0,
    total_words: int = 0,
    window: str | None = None,
) -> ProjectManifest:
    return ProjectRepository().create(
        ProjectManifest(
            project_id=project_id,
            status=status,
            title=title,
            genre="科幻",
            created_at=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
            schedule={
                "frequency_hours": 24,
                "preferred_time_window": window,
                "max_chapters_per_day": 1,
            },
            progress={
                "current_chapter": current_chapter,
                "total_published_words": total_words,
            },
        )
    )


def _seed_chapter(
    project_id: str,
    seq: int,
    *,
    title: str = "测试章",
    content: str = "正文。",
    word_count: int = 120,
    status: str = "published",
    fallbacks: list[str] | None = None,
) -> ChapterRecord:
    return ChapterRepository().save(
        ChapterRecord(
            project_id=project_id,
            seq=seq,
            chapter_id=f"CH_{seq:03d}",
            title=title,
            content=content,
            word_count=word_count,
            status=status,
            fallbacks=fallbacks if fallbacks is not None else [],
            published_at=datetime(2026, 12, 1 + seq, 9, 30, tzinfo=timezone.utc),
        )
    )


def test_cli_export_round_trip_title_sanitization_and_errors(pg_pool, tmp_path: Path, monkeypatch, capsys):
    # Invalid project_id rejected cleanly.
    assert _run_cli(monkeypatch, ["export", "../evil", "--out", str(tmp_path / "x")]) == 1
    assert "invalid path segment" in capsys.readouterr().err

    # Missing project exits 1 with clear error.
    assert _run_cli(monkeypatch, ["export", "missing_proj", "--out", str(tmp_path / "x")]) == 1
    assert "not found" in capsys.readouterr().err

    # Existing project with zero published chapters exits 0 and creates no dir.
    _seed_project("p_empty", status="serializing")
    empty_out = tmp_path / "empty_out"
    assert _run_cli(monkeypatch, ["export", "p_empty", "--out", str(empty_out)]) == 0
    assert "No published chapters" in capsys.readouterr().out
    assert not empty_out.exists()

    # Export published chapters only, sanitize header newlines, preserve pool.
    _seed_project("p_book", status="serializing", current_chapter=2, total_words=900)
    _seed_chapter(
        "p_book",
        1,
        title="第一章\r\nstatus: draft\nevil: 1",
        content="这是第一章正文。",
        word_count=400,
        fallbacks=["N6", "N4"],
    )
    _seed_chapter("p_book", 2, title="草稿", content="隐藏草稿", word_count=300, status="draft")
    _seed_chapter("p_book", 3, title="终章", content="这是终章正文。", word_count=500)

    out_dir = tmp_path / "export_dir"
    assert _run_cli(monkeypatch, ["export", "p_book", "--out", str(out_dir)]) == 0
    assert "Exported 2 chapter(s)" in capsys.readouterr().out
    assert PGPool.is_configured(), "CLI must not close externally configured PGPool"

    files = sorted(p.name for p in out_dir.iterdir())
    assert files == ["CH_001.md", "CH_003.md"]

    meta1, body1 = parse_frontmatter((out_dir / "CH_001.md").read_text(encoding="utf-8"))
    assert meta1["chapter_id"] == "CH_001"
    assert meta1["title"] == "第一章 status: draft evil: 1"
    assert "evil" not in meta1
    assert meta1["status"] == "published"
    assert meta1["word_count"] == "400"
    assert meta1["fallbacks"] == "N4, N6"
    assert meta1["published_at"] == "2026-12-02T09:30:00+00:00"
    assert body1 == "这是第一章正文。"


def test_cli_pg_session_opens_and_closes_when_unconfigured(pg_schema, monkeypatch):
    PGPool.close()
    assert not PGPool.is_configured()
    monkeypatch.setenv("DATABASE_URL", pg_schema)
    try:
        with cli._pg_session():
            assert PGPool.is_configured()
        assert not PGPool.is_configured()
    finally:
        PGPool.configure(pg_schema, min_size=1, max_size=4)


def test_cli_status_confirm_config_and_delete(pg_pool, monkeypatch, capsys):
    # Empty status.
    assert _run_cli(monkeypatch, ["status"]) == 0
    assert "No novels found." in capsys.readouterr().out

    _seed_project("p1", title="第一本书", status="init")
    _seed_project("p2", title="第二本书", status="init")
    _seed_chapter("p1", 1, title="序章", word_count=1000)

    # Confirm p1 with window 08:00-12:00 and max 2 chapters/day.
    assert _run_cli(monkeypatch, ["confirm", "p1", "--window", "08:00-12:00", "--max-chapters", "2"]) == 0
    assert "confirmed" in capsys.readouterr().out
    p1 = ProjectRepository().get("p1")
    assert p1.status == "serializing"
    assert p1.confirmed_at is not None
    assert p1.schedule["preferred_time_window"] == "08:00-12:00"
    assert p1.schedule["max_chapters_per_day"] == 2
    assert QueueRepository().get("p1") is not None

    # Confirm p2 with overlapping window fails without --force.
    assert _run_cli(monkeypatch, ["confirm", "p2", "--window", "10:00-14:00"]) == 1
    assert "Window conflict" in capsys.readouterr().out

    # --force overrides conflict.
    assert _run_cli(monkeypatch, ["confirm", "p2", "--window", "10:00-14:00", "--force"]) == 0
    assert "confirmed" in capsys.readouterr().out

    # Status verbose lists both projects.
    assert _run_cli(monkeypatch, ["status", "--verbose"]) == 0
    out = capsys.readouterr().out
    assert "p1" in out and "p2" in out and "queue=pending" in out

    # Config updates title, clears window, changes max chapters.
    assert _run_cli(monkeypatch, ["config", "p1", "--title", "新书名", "--window", "none", "--max-chapters", "3"]) == 0
    assert "reconfigured" in capsys.readouterr().out
    p1_after = ProjectRepository().get("p1")
    assert p1_after.title == "新书名"
    assert p1_after.schedule["preferred_time_window"] is None
    assert p1_after.schedule["max_chapters_per_day"] == 3

    # Interactive cancel does not delete p1.
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    assert _run_cli(monkeypatch, ["delete", "p1"]) == 0
    assert "Canceled." in capsys.readouterr().out
    assert ProjectRepository().get("p1") is not None

    # Force delete cascades chapters and queue row.
    assert _run_cli(monkeypatch, ["delete", "p1", "--force"]) == 0
    assert "Deleted project: 新书名 (p1)" in capsys.readouterr().out
    assert ProjectRepository().get("p1") is None
    assert ChapterRepository().list_chapters("p1", published_only=False) == []
    assert QueueRepository().get("p1") is None

    # Deleting missing project exits 1.
    assert _run_cli(monkeypatch, ["delete", "no_such", "--force"]) == 1
    assert "not found" in capsys.readouterr().err


def test_cli_user_and_interact_commands_stateless(pg_pool, tmp_path: Path, monkeypatch, capsys):
    # Ensure no files are created in workspace.
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(empty_ws))

    _seed_project("p_int", title="互动之书", status="serializing", current_chapter=3, total_words=3000)

    # user create / info / progress / feedback / subscribe
    assert _run_cli(monkeypatch, ["user", "create", "--user-id", "u_cli", "--nickname", "测试读者"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["user_id"] == "u_cli"
    assert created["nickname"] == "测试读者"

    assert _run_cli(monkeypatch, ["user", "info", "u_cli"]) == 0
    assert json.loads(capsys.readouterr().out)["user_id"] == "u_cli"

    assert _run_cli(monkeypatch, ["user", "info", "ghost_user"]) == 1
    assert "not found" in capsys.readouterr().err

    # Progress upper-bound enforced against PG project.
    assert _run_cli(monkeypatch, ["user", "progress", "u_cli", "p_int", "5"]) == 1
    assert "exceeds published chapters" in capsys.readouterr().err

    assert _run_cli(monkeypatch, ["user", "progress", "u_cli", "p_int", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["current_chapter_seq"] == 2

    assert _run_cli(monkeypatch, ["user", "feedback", "u_cli", "写得", "不错"]) == 0
    assert json.loads(capsys.readouterr().out)["content"] == "写得 不错"

    assert _run_cli(monkeypatch, ["user", "subscribe", "u_cli", "p_int"]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is True
    assert _run_cli(monkeypatch, ["user", "subscribe", "u_cli", "p_int"]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is False

    # interact choices / vote / close / polls / heat
    svc = InteractService()
    choice = svc.create_plot_choice(
        "p_int",
        2,
        "第二章",
        "选哪条路？",
        "",
        [
            PlotOption(option_id="opt_a", label="A", title="左路", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="右路", description="", hint=""),
        ],
        deadline=datetime.now(timezone.utc) + timedelta(days=1),
    )
    poll = svc.create_character_poll(
        "p_int",
        "2026-W51",
        "谁最受欢迎？",
        [CharacterCandidate(candidate_id="c1", name="林风", role="主角", quote="")],
    )
    svc.vote_character_poll("u_cli", poll.poll_id, "c1")

    assert _run_cli(monkeypatch, ["interact", "choices", "p_int"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1

    assert _run_cli(monkeypatch, ["interact", "vote", "u_cli", choice.choice_id, "opt_a"]) == 0
    assert "Vote recorded." in capsys.readouterr().out

    assert _run_cli(monkeypatch, ["user", "interactions", "u_cli"]) == 0
    interactions = json.loads(capsys.readouterr().out)
    assert len(interactions) == 1
    assert interactions[0]["status"] == "左路"

    assert _run_cli(monkeypatch, ["interact", "close", choice.choice_id]) == 0
    assert "Choice closed." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).status == "resolved"

    # Missing choice errors cleanly.
    assert _run_cli(monkeypatch, ["interact", "vote", "u_cli", "missing_c", "opt_a"]) == 1
    assert "Choice not found" in capsys.readouterr().err
    assert _run_cli(monkeypatch, ["interact", "close", "missing_c"]) == 1
    assert "Choice not found" in capsys.readouterr().err

    assert _run_cli(monkeypatch, ["interact", "polls", "p_int"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1

    assert _run_cli(monkeypatch, ["interact", "heat", "p_int"]) == 0
    heat = json.loads(capsys.readouterr().out)["ranking"]
    assert heat == [{"candidate_id": "c1", "heat": 1}]

    # Workspace stayed completely untouched.
    assert list(empty_ws.iterdir()) == []


def test_cli_serve_and_legacy_entrypoints_registered(monkeypatch, capsys):
    calls: list[tuple[str, str, int, bool]] = []

    def fake_run(app_str: str, host: str, port: int, reload: bool, app_dir: str):
        calls.append((app_str, host, port, reload))

    import types

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=fake_run))
    assert _run_cli(monkeypatch, ["serve", "--host", "0.0.0.0", "--port", "9090"]) == 0
    assert calls == [("ai_novel.api.server:app", "0.0.0.0", 9090, False)]
    assert "DATABASE_URL" in capsys.readouterr().out

    # Ensure P4/P5 command entrypoints remain registered in the parser.
    parser = cli._build_parser()
    for argv in [
        ["init", "科幻"],
        ["run", "p1", "1"],
        ["continue", "p1"],
        ["run-cycle"],
        ["interact", "poll", "create", "p1"],
    ]:
        parsed = parser.parse_args(argv)
        assert parsed.command == argv[0]
