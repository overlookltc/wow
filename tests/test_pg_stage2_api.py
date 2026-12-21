"""Stage P2-3 behavioral API & service tests against real PostgreSQL."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.user.models import ReadingProgress, User
from ai_novel.user.store import UserStore


def _seed_project(
    project_id: str,
    *,
    title: str = "星舰之影",
    current_chapter: int = 5,
    total_words: int = 12000,
) -> ProjectManifest:
    return ProjectRepository().create(
        ProjectManifest(
            project_id=project_id,
            status="serializing",
            title=title,
            genre="科幻",
            created_at=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
            progress={
                "current_chapter": current_chapter,
                "total_published_words": total_words,
            },
        )
    )


def _create_user(client: TestClient) -> tuple[str, dict[str, str]]:
    resp = client.post("/api/users")
    assert resp.status_code == 200
    data = resp.json()["data"]
    return data["user_id"], {"X-User-Token": data["api_token"]}


def test_lifespan_manages_pool_when_unconfigured(pg_schema, monkeypatch):
    PGPool.close()
    assert not PGPool.is_configured()
    monkeypatch.setenv("DATABASE_URL", pg_schema)

    with TestClient(app) as client:
        assert PGPool.is_configured()
        assert client.get("/health").status_code == 200
        assert client.get("/api/battle-ranking").status_code == 200

    assert not PGPool.is_configured()
    # Restore pool for fixture teardown truncation.
    PGPool.configure(pg_schema, min_size=1, max_size=4)


def test_auth_order_prevents_unauthenticated_resource_probing(pg_pool):
    _seed_project("p_auth", current_chapter=3)
    svc = InteractService()
    choice = svc.create_plot_choice(
        "p_auth",
        1,
        "第一章",
        "去还是留？",
        "",
        [
            PlotOption(option_id="a", label="A", title="留", description="", hint=""),
            PlotOption(option_id="b", label="B", title="走", description="", hint=""),
        ],
    )
    poll = svc.create_character_poll(
        "p_auth",
        "2026-W51",
        "人气角色？",
        [CharacterCandidate(candidate_id="c1", name="苏晚", role="主角", quote="")],
    )

    client = TestClient(app)
    existing_uid, valid_headers = _create_user(client)
    bad_headers = {"X-User-Token": "wrong_token"}

    # Unknown user cannot distinguish existing vs missing choice/poll/project.
    for path, payload in [
        (f"/api/choices/{choice.choice_id}/vote", {"user_id": "ghost", "option_id": "a"}),
        ("/api/choices/does_not_exist/vote", {"user_id": "ghost", "option_id": "a"}),
        (f"/api/polls/{poll.poll_id}/vote", {"user_id": "ghost", "candidate_id": "c1"}),
        ("/api/polls/does_not_exist/vote", {"user_id": "ghost", "candidate_id": "c1"}),
        ("/api/users/ghost/progress", {"project_id": "p_auth", "chapter_seq": 1}),
        ("/api/users/ghost/progress", {"project_id": "no_such_proj", "chapter_seq": 1}),
    ]:
        r = client.post(path, json=payload)
        assert r.status_code == 404
        assert r.json()["detail"] == "User not found"

    # Existing user with bad/missing token gets 401 before resource lookup.
    for path, payload in [
        (f"/api/choices/{choice.choice_id}/vote", {"user_id": existing_uid, "option_id": "a"}),
        ("/api/choices/does_not_exist/vote", {"user_id": existing_uid, "option_id": "a"}),
        (f"/api/polls/{poll.poll_id}/vote", {"user_id": existing_uid, "candidate_id": "c1"}),
        ("/api/polls/does_not_exist/vote", {"user_id": existing_uid, "candidate_id": "c1"}),
        (f"/api/users/{existing_uid}/progress", {"project_id": "p_auth", "chapter_seq": 1}),
        (f"/api/users/{existing_uid}/progress", {"project_id": "no_such_proj", "chapter_seq": 1}),
    ]:
        r = client.post(path, json=payload, headers=bad_headers)
        assert r.status_code == 401

    assert client.get(f"/api/users/{existing_uid}/progress/p_auth", headers=bad_headers).status_code == 401
    assert client.get(f"/api/users/{existing_uid}/interactions", headers=bad_headers).status_code == 401

    # Authenticated user gets real 404 for missing resources.
    r_choice = client.post(
        "/api/choices/does_not_exist/vote",
        json={"user_id": existing_uid, "option_id": "a"},
        headers=valid_headers,
    )
    assert r_choice.status_code == 404
    assert r_choice.json()["detail"] == "Choice not found"

    r_poll = client.post(
        "/api/polls/does_not_exist/vote",
        json={"user_id": existing_uid, "candidate_id": "c1"},
        headers=valid_headers,
    )
    assert r_poll.status_code == 404
    assert r_poll.json()["detail"] == "Poll not found"

    r_prog_missing = client.post(
        f"/api/users/{existing_uid}/progress",
        json={"project_id": "no_such_proj", "chapter_seq": 1},
        headers=valid_headers,
    )
    assert r_prog_missing.status_code == 404


def test_full_reader_api_flow_progress_choices_polls_and_stats(pg_pool):
    _seed_project("p1", title="长夜灯塔", current_chapter=4, total_words=8800)
    _seed_project("p2", title="深海来信", current_chapter=2, total_words=4400)

    client = TestClient(app)
    u1, h1 = _create_user(client)
    u2, h2 = _create_user(client)

    # Progress upper-bound check against PG projects.progress.current_chapter.
    too_far = client.post(
        f"/api/users/{u1}/progress",
        json={"project_id": "p1", "chapter_seq": 5, "percent": 10},
        headers=h1,
    )
    assert too_far.status_code == 400

    assert client.post(
        f"/api/users/{u1}/progress",
        json={"project_id": "p1", "chapter_seq": 4, "chapter_title": "第四章", "percent": 80},
        headers=h1,
    ).status_code == 200
    assert client.post(
        f"/api/users/{u2}/progress",
        json={"project_id": "p1", "chapter_seq": 2, "chapter_title": "第二章", "percent": 40},
        headers=h2,
    ).status_code == 200
    prog = client.get(f"/api/users/{u1}/progress/p1", headers=h1).json()["data"]
    assert prog["current_chapter_seq"] == 4
    assert prog["percent"] == 80

    # Choices: current -> vote -> change vote -> resolved with weighted winner.
    svc = InteractService()
    choice = svc.create_plot_choice(
        "p1",
        4,
        "第四章",
        "是否点燃灯塔？",
        "",
        [
            PlotOption(option_id="opt_a", label="A", title="点燃", description="", hint="引来船队"),
            PlotOption(option_id="opt_b", label="B", title="熄灭", description="", hint="隐蔽自身"),
        ],
        deadline=datetime.now(timezone.utc) + timedelta(hours=12),
    )
    cur_choice = client.get("/api/novels/p1/choices/current").json()["data"]
    assert cur_choice["choice_id"] == choice.choice_id

    assert client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": u1, "option_id": "opt_a"},
        headers=h1,
    ).status_code == 200
    assert client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": u1, "option_id": "opt_b"},
        headers=h1,
    ).status_code == 200
    assert client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": u2, "option_id": "opt_b"},
        headers=h2,
    ).status_code == 200

    interactions = client.get(f"/api/users/{u1}/interactions", headers=h1).json()["data"]
    assert len(interactions) == 1
    assert interactions[0]["type"] == "plot_choice"
    assert interactions[0]["status"] == "熄灭"

    # Weighted settlement explicitly passes winner_option_id even if raw votes favor opt_b.
    closed = svc.close_plot_choice(choice.choice_id, winner_option_id="opt_a")
    assert closed.status == "resolved"
    assert closed.winner_option_id == "opt_a"

    resolved = client.get("/api/novels/p1/choices/resolved").json()["data"]
    assert resolved["winner_option_id"] == "opt_a"
    assert resolved["total_votes"] == 2
    assert client.get("/api/novels/p1/choices/current").json()["data"] is None

    # Polls: closed week + active week + heat ranking + battle ranking + stats.
    old_poll = svc.create_character_poll(
        "p1",
        "2026-W50",
        "上周角色",
        [
            CharacterCandidate(candidate_id="c1", name="阿灯", role="主角", quote=""),
            CharacterCandidate(candidate_id="c2", name="老船长", role="配角", quote=""),
        ],
    )
    assert client.post(
        f"/api/polls/{old_poll.poll_id}/vote",
        json={"user_id": u1, "candidate_id": "c1"},
        headers=h1,
    ).status_code == 200

    new_poll = svc.create_character_poll(
        "p1",
        "2026-W51",
        "本周角色",
        [
            CharacterCandidate(candidate_id="c1", name="阿灯", role="主角", quote=""),
            CharacterCandidate(candidate_id="c2", name="老船长", role="配角", quote=""),
        ],
    )
    assert client.post(
        f"/api/polls/{new_poll.poll_id}/vote",
        json={"user_id": u1, "candidate_id": "c2"},
        headers=h1,
    ).status_code == 200
    assert client.post(
        f"/api/polls/{new_poll.poll_id}/vote",
        json={"user_id": u2, "candidate_id": "c2"},
        headers=h2,
    ).status_code == 200

    recent = client.get("/api/novels/p1/polls/recent").json()["data"]
    assert len(recent) == 1 and recent[0]["poll_id"] == old_poll.poll_id

    heat = client.get("/api/novels/p1/heat-ranking").json()["data"]["ranking"]
    assert [item["candidate_id"] for item in heat] == ["c2", "c1"]

    # Add a second novel poll so battle ranking compares raw vs normalized.
    UserStore().save_progress(ReadingProgress(user_id=u1, project_id="p2", current_chapter_seq=1))
    p2_poll = svc.create_character_poll(
        "p2",
        "2026-W51",
        "深海角色",
        [CharacterCandidate(candidate_id="d1", name="林潜", role="主角", quote="")],
    )
    svc.vote_character_poll(u1, p2_poll.poll_id, "d1")
    svc.vote_character_poll(u2, p2_poll.poll_id, "d1")

    battle = client.get("/api/battle-ranking").json()["data"]
    assert battle["raw_ranking"][0]["votes"] == 2
    assert battle["normalized_ranking"][0]["name"] == "林潜"
    assert battle["normalized_ranking"][0]["score"] == 200.0

    stats = client.get("/api/novels/p1/stats").json()["data"]
    assert stats == {
        "total_chapters": 4,
        "total_words": 8800,
        "total_readers": 2,
        "total_interactions": 3,
        "total_votes": 5,
    }


def test_concurrent_create_character_poll_keeps_single_active_poll(pg_pool):
    _seed_project("p_race")
    svc = InteractService()
    barrier = threading.Barrier(4)

    def create_one(idx: int):
        barrier.wait()
        return svc.create_character_poll(
            "p_race",
            f"2026-W{40 + idx}",
            f"Q{idx}",
            [CharacterCandidate(candidate_id="c1", name="甲", role="主角", quote="")],
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(create_one, range(4)))

    polls = svc.list_character_polls("p_race")
    assert len(polls) == 4
    active = [p for p in polls if p.status == "active"]
    assert len(active) == 1
