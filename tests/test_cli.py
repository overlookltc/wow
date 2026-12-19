import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.cli import main
from ai_novel.db.connection import DBManager


def _db_conn(workspace_dir: Path):
    """Get platform.db connection for test verification."""
    db_path = workspace_dir / "workspace" / "platform.db"
    return DBManager.get(db_path)


def run_cli(argv: list[str], cwd: Path):
    with patch("sys.argv", ["cli"] + argv):
        old_cwd = os.getcwd()
        os.chdir(cwd)
        try:
            main()
        finally:
            os.chdir(old_cwd)


def test_cli_user_get_or_create():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["AI_NOVEL_WORKSPACE"] = str(tmp_path / "workspace")
        run_cli(["user", "get", "u1"], tmp_path)
        conn = _db_conn(tmp_path)
        row = conn.execute("SELECT user_id, nickname FROM users WHERE user_id = ?", ("u1",)).fetchone()
        assert row is not None
        assert row["user_id"] == "u1"


def test_cli_user_progress_update():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["AI_NOVEL_WORKSPACE"] = str(tmp_path / "workspace")
        run_cli(["user", "get", "u1"], tmp_path)
        run_cli(["user", "progress", "u1", "p1", "5"], tmp_path)
        conn = _db_conn(tmp_path)
        row = conn.execute("SELECT chapter_seq FROM reading_progress WHERE user_id = ? AND project_id = ?", ("u1", "p1")).fetchone()
        assert row is not None
        assert row["chapter_seq"] == 5


def test_cli_user_feedback():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["AI_NOVEL_WORKSPACE"] = str(tmp_path / "workspace")
        run_cli(["user", "feedback", "u1", "Great chapter!"], tmp_path)
        conn = _db_conn(tmp_path)
        row = conn.execute("SELECT content FROM feedbacks WHERE user_id = ?", ("u1",)).fetchone()
        assert row is not None
        assert row["content"] == "Great chapter!"


def test_cli_user_subscribe_toggle():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["AI_NOVEL_WORKSPACE"] = str(tmp_path / "workspace")
        run_cli(["user", "subscribe", "u1", "p1"], tmp_path)
        conn = _db_conn(tmp_path)
        row = conn.execute("SELECT enabled FROM subscriptions WHERE user_id = ? AND project_id = ?", ("u1", "p1")).fetchone()
        assert row is not None
        assert row["enabled"] == 1
        run_cli(["user", "subscribe", "u1", "p1"], tmp_path)
        row = conn.execute("SELECT enabled FROM subscriptions WHERE user_id = ? AND project_id = ?", ("u1", "p1")).fetchone()
        assert row["enabled"] == 0


# ── interact (data lives in SQLite; seeded through InteractService) ────────

def _interact_project(tmp_path, monkeypatch):
    from ai_novel.interact.models import CharacterCandidate, PlotOption
    from ai_novel.interact.service import InteractService

    workspace = tmp_path / "workspace"
    project_dir = workspace / "p1"
    project_dir.mkdir(parents=True)
    (project_dir / "manifest.json").write_text(
        json.dumps({"project_id": "p1", "status": "serializing", "title": "T", "genre": "G",
                    "created_at": "2024-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    from tests.conftest import register_users
    register_users(project_dir, "u1", "u2", "u3")
    svc = InteractService(project_dir)
    choice = svc.create_plot_choice("p1", 1, "C1", "Q?", "", [
        PlotOption(option_id="a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="B", description="", hint=""),
    ])
    poll = svc.create_character_poll("p1", "2026-W16", "Q?", [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote=""),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote=""),
    ])
    return svc, choice, poll


def test_cli_interact_choices_list(tmp_path, monkeypatch, capsys):
    _, choice, _ = _interact_project(tmp_path, monkeypatch)
    run_cli(["interact", "choices", "p1"], tmp_path)
    assert [c["choice_id"] for c in json.loads(capsys.readouterr().out)] == [choice.choice_id]


def test_cli_interact_vote_and_close(tmp_path, monkeypatch, capsys):
    svc, choice, _ = _interact_project(tmp_path, monkeypatch)
    run_cli(["interact", "vote", "u1", choice.choice_id, "b"], tmp_path)
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1

    run_cli(["interact", "close", choice.choice_id], tmp_path)
    assert "Choice closed." in capsys.readouterr().out
    closed = svc.get_plot_choice(choice.choice_id)
    assert (closed.status, closed.winner_option_id) == ("resolved", "b")


def test_cli_interact_vote_unknown_choice(tmp_path, monkeypatch, capsys):
    _interact_project(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as exited:
        run_cli(["interact", "vote", "u1", "pc_missing", "a"], tmp_path)
    assert exited.value.code == 1
    assert "Choice not found" in capsys.readouterr().out


def test_cli_interact_polls_list(tmp_path, monkeypatch, capsys):
    _, _, poll = _interact_project(tmp_path, monkeypatch)
    run_cli(["interact", "polls", "p1"], tmp_path)
    assert [p["poll_id"] for p in json.loads(capsys.readouterr().out)] == [poll.poll_id]


def test_cli_interact_heat(tmp_path, monkeypatch, capsys):
    svc, _, poll = _interact_project(tmp_path, monkeypatch)
    for user, cand in (("u1", "c1"), ("u2", "c1"), ("u3", "c2")):
        svc.vote_character_poll(user, poll.poll_id, cand)
    run_cli(["interact", "heat", "p1"], tmp_path)
    ranking = json.loads(capsys.readouterr().out)["ranking"]
    assert [(r["candidate_id"], r["heat"]) for r in ranking] == [("c1", 2), ("c2", 1)]
