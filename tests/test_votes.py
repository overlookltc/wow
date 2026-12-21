"""Vote integrity against PostgreSQL: deadline enforcement, atomic counts from records."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption, VoteRecord
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.user.models import User
from ai_novel.user.store import UserStore


def _project(pid: str = "p1") -> str:
    ProjectRepository().upsert(
        ProjectManifest(
            project_id=pid,
            status="serializing",
            title="T",
            genre="G",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
    )
    return pid


def _register(*user_ids: str) -> None:
    store = UserStore()
    for uid in user_ids:
        store.save_user(User(user_id=uid))


def _choice(svc: InteractService, pid: str = "p1", deadline_days: int = 7):
    opts = [
        PlotOption(option_id=o, label=o, title=o, description="", hint="")
        for o in ("opt_a", "opt_b")
    ]
    return svc.create_plot_choice(pid, 1, "C1", "Q?", "", opts, deadline_days=deadline_days)


def _counts(choice):
    return {o.option_id: o.vote_count for o in choice.options}, choice.total_votes


@pytest.fixture
def svc(pg_pool):
    _project("p1")
    _register(*[f"u{i}" for i in range(40)])
    return InteractService()


def test_vote_after_deadline_is_rejected(svc):
    pc = _choice(svc, deadline_days=-1)
    with pytest.raises(ValueError, match="closed"):
        svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    assert _counts(svc.get_plot_choice(pc.choice_id)) == ({"opt_a": 0, "opt_b": 0}, 0)
    assert svc.store.get_user_vote("u1", pc.choice_id) is None


def test_api_vote_after_deadline_returns_400(pg_pool):
    from ai_novel.api.server import app

    _project("api_p")
    _register("u1")
    pc = _choice(InteractService(), pid="api_p", deadline_days=-1)
    token = UserStore().get_user("u1").api_token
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
    assert _counts(svc.vote_plot_choice("u1", pc.choice_id, "opt_b")) == (
        {"opt_a": 1, "opt_b": 1},
        2,
    )


def test_stale_count_cache_is_healed_by_next_vote(svc):
    pc = _choice(svc)
    svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    # Corrupt the cached counts (e.g. a past partial write)
    choice = svc.get_plot_choice(pc.choice_id)
    choice.options[0].vote_count, choice.total_votes = 99, 99
    svc.store.save_plot_choice(choice)

    after = svc.vote_plot_choice("u2", pc.choice_id, "opt_b")
    assert _counts(after) == ({"opt_a": 1, "opt_b": 1}, 2)


def test_failed_count_update_rolls_back_vote_atomically(svc):
    pc = _choice(svc)
    with patch(
        "ai_novel.db.interact_repo.InteractRepository._recompute_plot_choice_counts_locked",
        side_effect=RuntimeError("recompute failed"),
    ):
        with pytest.raises(RuntimeError, match="recompute failed"):
            svc.vote_plot_choice("u1", pc.choice_id, "opt_a")
    # Single PG transaction rolled back both the vote row and the cached counts.
    assert svc.store.get_user_vote("u1", pc.choice_id) is None
    after = svc.vote_plot_choice("u2", pc.choice_id, "opt_a")
    assert _counts(after) == ({"opt_a": 1, "opt_b": 0}, 1)


def test_concurrent_votes_are_all_counted(svc):
    pc = _choice(svc)
    users = [f"u{i}" for i in range(40)]

    def vote(uid):
        svc.vote_plot_choice(uid, pc.choice_id, "opt_a" if int(uid[1:]) % 2 else "opt_b")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(vote, users))
    assert _counts(svc.get_plot_choice(pc.choice_id)) == ({"opt_a": 20, "opt_b": 20}, 40)


def test_character_poll_counts_follow_records(svc):
    cands = [
        CharacterCandidate(candidate_id=c, name=c, role="", quote="", avatar_gradient=[])
        for c in ("c1", "c2")
    ]
    poll = svc.create_character_poll("p1", "2026-W48", "Q?", cands)
    svc.vote_character_poll("u1", poll.poll_id, "c1")
    svc.vote_character_poll("u2", poll.poll_id, "c1")
    after = svc.vote_character_poll("u1", poll.poll_id, "c2")
    assert {c.candidate_id: c.vote_count for c in after.candidates} == {"c1": 1, "c2": 1}
    assert after.total_votes == 2


def test_record_vote_for_missing_choice_fails_loudly(svc):
    with pytest.raises(ValueError, match="not found"):
        svc.store.record_vote(
            VoteRecord(
                vote_id="v",
                user_id="u1",
                poll_type="plot_choice",
                poll_id="pc_unknown",
                option_id="opt_a",
            )
        )
