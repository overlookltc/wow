"""Battle ranks stay on the list they belong to, and an empty database returns empty rankings."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.user.models import ReadingProgress, User
from ai_novel.user.store import UserStore


def _novel(project_id: str, title: str) -> None:
    ProjectRepository().upsert(
        ProjectManifest(
            project_id=project_id,
            status="serializing",
            title=title,
            genre="奇幻",
            created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
    )


def test_raw_and_normalized_ranks_stay_independent(pg_pool):
    _novel("popular", "人多票多")
    _novel("keen", "人少票密")
    users = UserStore()
    for index in range(4):
        users.save_user(User(user_id=f"pop{index}"))
        users.save_progress(
            ReadingProgress(user_id=f"pop{index}", project_id="popular", current_chapter_seq=1)
        )
    users.save_user(User(user_id="keen0"))
    users.save_progress(
        ReadingProgress(user_id="keen0", project_id="keen", current_chapter_seq=1)
    )

    svc = InteractService()
    pop_poll = svc.create_character_poll(
        "popular",
        "2026-W49",
        "谁？",
        [CharacterCandidate(candidate_id="c_pop", name="甲", role="主角", quote="")],
    )
    keen_poll = svc.create_character_poll(
        "keen",
        "2026-W49",
        "谁？",
        [CharacterCandidate(candidate_id="c_keen", name="乙", role="主角", quote="")],
    )
    for index in range(4):
        svc.vote_character_poll(f"pop{index}", pop_poll.poll_id, "c_pop")
    svc.vote_character_poll("keen0", keen_poll.poll_id, "c_keen")
    svc.vote_character_poll("pop0", keen_poll.poll_id, "c_keen")
    svc.vote_character_poll("pop1", keen_poll.poll_id, "c_keen")

    body = TestClient(app).get("/api/battle-ranking").json()
    raw = body["data"]["raw_ranking"]
    normalized = body["data"]["normalized_ranking"]
    assert [item["name"] for item in raw] == ["甲", "乙"]
    assert [item["rank"] for item in raw] == [1, 2]
    assert [item["name"] for item in normalized] == ["乙", "甲"]
    assert [item["rank"] for item in normalized] == [1, 2]


def test_empty_database_returns_empty_rankings(pg_pool):
    response = TestClient(app).get("/api/battle-ranking")
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["raw_ranking"] == []
    assert body["data"]["normalized_ranking"] == []
