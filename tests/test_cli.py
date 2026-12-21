import json
from unittest.mock import patch

import pytest

from ai_novel.cli import main
from tests._pg_helpers import create_project, register_pg_users


def run_cli(argv: list[str]):
    with patch("sys.argv", ["cli"] + argv):
        main()


def test_cli_user_get_or_create(pg_pool):
    run_cli(["user", "get", "u1"])
    with pg_pool.connection() as conn:
        row = conn.execute("SELECT user_id, nickname FROM users WHERE user_id = %s", ("u1",)).fetchone()
    assert row is not None
    assert row["user_id"] == "u1"


def test_cli_user_progress_update(pg_pool):
    create_project("p1", progress={"current_chapter": 10})
    run_cli(["user", "get", "u1"])
    run_cli(["user", "progress", "u1", "p1", "5"])
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT chapter_seq FROM reading_progress WHERE user_id = %s AND project_id = %s",
            ("u1", "p1"),
        ).fetchone()
    assert row is not None
    assert row["chapter_seq"] == 5


def test_cli_user_feedback(pg_pool):
    run_cli(["user", "get", "u1"])
    run_cli(["user", "feedback", "u1", "Great chapter!"])
    with pg_pool.connection() as conn:
        row = conn.execute("SELECT content FROM feedbacks WHERE user_id = %s", ("u1",)).fetchone()
    assert row is not None
    assert row["content"] == "Great chapter!"


def test_cli_user_subscribe_toggle(pg_pool):
    create_project("p1")
    run_cli(["user", "get", "u1"])
    run_cli(["user", "subscribe", "u1", "p1"])
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT enabled FROM subscriptions WHERE user_id = %s AND project_id = %s",
            ("u1", "p1"),
        ).fetchone()
    assert row is not None
    assert row["enabled"] is True
    run_cli(["user", "subscribe", "u1", "p1"])
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT enabled FROM subscriptions WHERE user_id = %s AND project_id = %s",
            ("u1", "p1"),
        ).fetchone()
    assert row is not None
    assert row["enabled"] is False


# ── interact (data lives in PostgreSQL; seeded through InteractService) ────

def _interact_project():
    from ai_novel.interact.models import CharacterCandidate, PlotOption
    from ai_novel.interact.service import InteractService

    create_project("p1", status="serializing", title="T", genre="G")
    register_pg_users("u1", "u2", "u3")
    svc = InteractService()
    choice = svc.create_plot_choice("p1", 1, "C1", "Q?", "", [
        PlotOption(option_id="a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="B", description="", hint=""),
    ])
    poll = svc.create_character_poll("p1", "2026-W16", "Q?", [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote=""),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote=""),
    ])
    return svc, choice, poll


def test_cli_interact_choices_list(pg_pool, capsys):
    _, choice, _ = _interact_project()
    run_cli(["interact", "choices", "p1"])
    assert [c["choice_id"] for c in json.loads(capsys.readouterr().out)] == [choice.choice_id]


def test_cli_interact_vote_and_close(pg_pool, capsys):
    svc, choice, _ = _interact_project()
    run_cli(["interact", "vote", "u1", choice.choice_id, "b"])
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1

    run_cli(["interact", "close", choice.choice_id])
    assert "Choice closed." in capsys.readouterr().out
    closed = svc.get_plot_choice(choice.choice_id)
    assert (closed.status, closed.winner_option_id) == ("resolved", "b")


def test_cli_interact_vote_unknown_choice(pg_pool, capsys):
    _interact_project()
    with pytest.raises(SystemExit) as exited:
        run_cli(["interact", "vote", "u1", "pc_missing", "a"])
    assert exited.value.code == 1
    assert "Choice not found" in capsys.readouterr().err


def test_cli_interact_polls_list(pg_pool, capsys):
    _, _, poll = _interact_project()
    run_cli(["interact", "polls", "p1"])
    assert [p["poll_id"] for p in json.loads(capsys.readouterr().out)] == [poll.poll_id]


def test_cli_interact_heat(pg_pool, capsys):
    svc, _, poll = _interact_project()
    for user, cand in (("u1", "c1"), ("u2", "c1"), ("u3", "c2")):
        svc.vote_character_poll(user, poll.poll_id, cand)
    run_cli(["interact", "heat", "p1"])
    ranking = json.loads(capsys.readouterr().out)["ranking"]
    assert [(r["candidate_id"], r["heat"]) for r in ranking] == [("c1", 2), ("c2", 1)]
