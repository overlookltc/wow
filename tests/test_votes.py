"""Vote integrity (review task 2): deadline enforcement, counts derived from vote records."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.db.connection import DBManager
from ai_novel.interact.models import CharacterCandidate, PlotOption, VoteRecord
from ai_novel.interact.service import InteractService


def _project(tmp_path, pid="p1"):
    d = tmp_path / pid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({
        "project_id": pid, "status": "serializing", "title": "T", "genre": "G",
        "created_at": "2024-01-01T00:00:00Z"}), encoding="utf-8")
    return d


def _choice(svc, pid="p1", deadline_days=7):
    opts = [PlotOption(option_id=o, label=o, title=o, description="", hint="") for o in ("opt_a", "opt_b")]
    return svc.create_plot_choice(pid, 1, "C1", "Q?", "", opts, deadline_days=deadline_days)


def _counts(choice):
    return {o.option_id: o.vote_count for o in choice.options}, choice.total_votes


@pytest.fixture
def svc(tmp_path):
    from tests.conftest import register_users
    project = _project(tmp_path)
    register_users(project, "u1", "u2", *[f"u{i}" for i in range(40)])
    return InteractService(project)


def test_vote_after_deadline_is_rejected(svc):
    pc = _choice(svc, deadline_days=-1)
    with pytest.raises(ValueError, match="closed"):
        svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    assert _counts(svc.get_plot_choice(pc.choice_id)) == ({"opt_a": 0, "opt_b": 0}, 0)
    assert svc.store.get_user_vote("u1", pc.choice_id) is None


def test_api_vote_after_deadline_returns_400(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.api.server import app
    from ai_novel.user.store import UserStore
    from tests.conftest import register_users
    project = _project(tmp_path, "api_p")
    register_users(project, "u1")
    pc = _choice(InteractService(project), pid="api_p", deadline_days=-1)
    token = UserStore(tmp_path).get_user("u1").api_token
    resp = TestClient(app).post(
        f"/api/choices/{pc.choice_id}/vote",
        json={"user_id": "u1", "option_id": "opt_a"},
        headers={"X-User-Token": token},
    )
    assert resp.status_code == 400


def test_change_vote_moves_count_without_changing_total(svc):
    pc = _choice(svc)
    svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    svc.vote_plot_choice("u2", pc.choice_id, "opt_a")
    after = svc.vote_plot_choice("u1", pc.choice_id, "opt_b")
    assert _counts(after) == ({"opt_a": 1, "opt_b": 1}, 2)
    # Re-voting the same option is a no-op
    assert _counts(svc.vote_plot_choice("u1", pc.choice_id, "opt_b")) == ({"opt_a": 1, "opt_b": 1}, 2)


def test_stale_count_cache_is_healed_by_next_vote(svc):
    pc = _choice(svc)
    svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    # Corrupt the cached counts (e.g. a past partial write)
    choice = svc.get_plot_choice(pc.choice_id)
    choice.options[0].vote_count, choice.total_votes = 99, 99
    svc.store.save_plot_choice(choice)

    after = svc.vote_plot_choice("u2", pc.choice_id, "opt_b")
    assert _counts(after) == ({"opt_a": 1, "opt_b": 1}, 2)


def test_vote_record_survives_failed_count_update(svc):
    pc = _choice(svc)
    with patch("ai_novel.db.interact_repo.InteractRepository.recompute_plot_choice_counts",
               side_effect=RuntimeError("novel.db locked")):
        with pytest.raises(RuntimeError):
            svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    assert svc.store.get_user_vote("u1", pc.choice_id).option_id == "opt_a"
    after = svc.vote_plot_choice("u2", pc.choice_id, "opt_a")
    assert _counts(after) == ({"opt_a": 2, "opt_b": 0}, 2)  # u1's vote is counted


def test_concurrent_votes_are_all_counted(svc):
    pc = _choice(svc)
    users = [f"u{i}" for i in range(40)]

    def vote(uid):
        try:
            svc.vote_plot_choice(uid, pc.choice_id, "opt_a" if int(uid[1:]) % 2 else "opt_b")
        finally:
            DBManager.close_all()  # per-thread connections

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(vote, users))
    assert _counts(svc.get_plot_choice(pc.choice_id)) == ({"opt_a": 20, "opt_b": 20}, 40)


def test_character_poll_counts_follow_records(svc):
    cands = [CharacterCandidate(candidate_id=c, name=c, role="", quote="", avatar_gradient=[]) for c in ("c1", "c2")]
    poll = svc.create_character_poll("p1", "2026-W48", "Q?", cands)
    svc.vote_character_poll("u1", poll.poll_id, "c1")
    svc.vote_character_poll("u2", poll.poll_id, "c1")
    after = svc.vote_character_poll("u1", poll.poll_id, "c2")
    assert {c.candidate_id: c.vote_count for c in after.candidates} == {"c1": 1, "c2": 1}
    assert after.total_votes == 2


def test_record_vote_for_unregistered_choice_fails_loudly(svc):
    with pytest.raises(ValueError, match="not registered"):
        svc.store.record_vote(VoteRecord(vote_id="v", user_id="u1", poll_type="plot_choice",
                                         poll_id="pc_unknown", option_id="opt_a"))
