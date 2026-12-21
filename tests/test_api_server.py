from fastapi.testclient import TestClient
import json
import os
import pytest
import shutil
from pathlib import Path

from ai_novel.api.server import app

client = TestClient(app)

def _workspace() -> Path:
    # Resolved per call: conftest points AI_NOVEL_WORKSPACE at a per-test temp dir.
    return Path(os.environ["AI_NOVEL_WORKSPACE"]).resolve()


TEST_PROJECT = "test_api_project"


def _project_dir() -> Path:
    return _workspace() / TEST_PROJECT


def _cleanup() -> None:
    target = _project_dir()
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def _make_manifest(project_dir: Path) -> None:
    data = {
        "project_id": TEST_PROJECT,
        "status": "serializing",
        "title": "Test Novel",
        "genre": "sci-fi",
        "synopsis": "A test story.",
        "tags": ["悬疑", "文艺"],
        "season": "第一季",
        "update_schedule": "每周一更",
        "created_at": "2024-01-01T00:00:00Z",
        "progress": {"current_chapter": 2, "total_published_words": 5000},
    }
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _make_chapter(project_dir: Path, stem: str, body: str, frontmatter: dict | None = None) -> None:
    chapters_dir = project_dir / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)
    fm = frontmatter or {}
    lines = ["---"]
    for k, v in fm.items():
        lines.append(f"{k}: {v}")
    lines.append("---")
    lines.append("")
    lines.append(body)
    (chapters_dir / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")


def _setup_test_project() -> None:
    _cleanup()
    project_dir = _project_dir()
    _make_manifest(project_dir)
    _make_chapter(
        project_dir,
        "CH_001",
        "这是第一章的内容。",
        {"title": "第一章标题", "word_count": 100, "published_at": "2024-01-01T00:00:00Z"},
    )
    _make_chapter(
        project_dir,
        "CH_002",
        "这是第二章的内容。",
        {"title": "第二章标题", "word_count": 150, "published_at": "2024-01-02T00:00:00Z"},
    )


class TestHealth:
    def test_health(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestPathTraversal:
    def test_project_routes_reject_parent_traversal(self):
        from ai_novel.api.routes.novels import get_novel_profile
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            get_novel_profile("../outside")
        assert exc_info.value.status_code == 400

    def test_project_routes_reject_absolute_like_project_ids_if_applicable(self):
        from ai_novel.api.routes.novels import get_novel_profile
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            get_novel_profile("etc/passwd")
        assert exc_info.value.status_code == 400



class TestNovelRoutes:
    def test_get_profile_404(self):
        response = client.get("/api/novels/nonexistent/profile")
        assert response.status_code == 404

    def test_get_profile_success(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/profile")
            assert response.status_code == 200
            data = response.json()["data"]
            assert data["title"] == "Test Novel"
            assert data["total_chapters"] == 2
            assert data["total_words"] == 5000
            assert data["status"] == "serializing"
            assert data["tags"] == ["悬疑", "文艺"]
        finally:
            _cleanup()


class TestChapterRoutes:
    def test_list_chapters_empty(self):
        _cleanup()
        project_dir = _project_dir()
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": TEST_PROJECT}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (project_dir / "chapters").mkdir(parents=True, exist_ok=True)
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters")
            assert response.status_code == 200
            data = response.json()["data"]
            assert data["chapters"] == []
        finally:
            _cleanup()

    def test_list_chapters_404_novel(self):
        response = client.get("/api/novels/nonexistent/chapters")
        assert response.status_code == 404

    def test_get_chapter_not_found(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters/999")
            assert response.status_code == 404
        finally:
            _cleanup()

    def test_get_chapter_success(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters/1")
            assert response.status_code == 200
            data = response.json()["data"]
            assert data["seq"] == 1
            assert data["title"] == "第一章标题"
            assert "这是第一章的内容" in data["body"]
            # Task 1: published_at must be returned from frontmatter
            assert data["published_at"] == "2024-01-01T00:00:00Z"
        finally:
            _cleanup()

    def test_list_chapters_success(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters")
            assert response.status_code == 200
            data = response.json()["data"]
            assert len(data["chapters"]) == 2
            assert data["chapters"][0]["seq"] == 1
            assert data["chapters"][1]["seq"] == 2
        finally:
            _cleanup()

    def test_get_latest_chapter_404_no_chapters(self):
        _cleanup()
        project_dir = _project_dir()
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": TEST_PROJECT}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (project_dir / "chapters").mkdir(parents=True, exist_ok=True)
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters/latest")
            assert response.status_code == 404
        finally:
            _cleanup()

    def test_get_latest_chapter_success(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters/latest")
            assert response.status_code == 200
            data = response.json()["data"]
            assert data["seq"] == 2
            assert data["title"] == "第二章标题"
            # Task 1: published_at must be present in latest chapter
            assert data["published_at"] == "2024-01-02T00:00:00Z"
        finally:
            _cleanup()


def _seed_pg_project() -> None:
    from datetime import datetime, timezone

    from ai_novel.db.project_repo import ProjectRepository
    from ai_novel.models import ProjectManifest

    ProjectRepository().upsert(
        ProjectManifest(
            project_id=TEST_PROJECT,
            status="serializing",
            title="Test Novel",
            genre="sci-fi",
            synopsis="A test story.",
            tags=["悬疑", "文艺"],
            season="第一季",
            update_schedule="每周一更",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            progress={"current_chapter": 2, "total_published_words": 5000},
        )
    )


class TestUserRoutes:
    def test_create_user(self, pg_pool):
        response = client.post("/api/users")
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 0
        assert "user_id" in data["data"]
        assert data["data"]["nickname"] == "一个安静的读者"

    def test_get_user_not_found(self, pg_pool):
        response = client.get("/api/users/nonexistent")
        assert response.status_code == 404

    def test_users_get_rejects_invalid_user_id_400(self, pg_pool):
        response = client.get("/api/users/%5C%5Cevil")
        assert response.status_code == 400

    def test_users_interactions_rejects_invalid_user_id_400(self, pg_pool):
        response = client.get("/api/users/%5C%5Cevil/interactions")
        assert response.status_code == 400

    def test_users_progress_rejects_invalid_project_id_400(self, pg_pool):
        created = client.post("/api/users").json()["data"]
        response = client.get(
            f"/api/users/{created['user_id']}/progress/%5C%5Cevil",
            headers={"X-User-Token": created["api_token"]},
        )
        assert response.status_code == 400


class TestVoteRoutes:
    def test_vote_choice_returns_400_for_unknown_option(self, pg_pool):
        from ai_novel.interact.service import InteractService
        from ai_novel.interact.models import PlotOption
        _seed_pg_project()
        svc = InteractService()
        choice = svc.create_plot_choice(
            TEST_PROJECT, 1, "第一章", "选什么？", "",
            [PlotOption(option_id="a", label="A", title="A", description="", hint="")]
        )
        created = client.post("/api/users")
        user_id = created.json()["data"]["user_id"]
        token = created.json()["data"]["api_token"]
        response = client.post(
            f"/api/choices/{choice.choice_id}/vote",
            json={"user_id": user_id, "option_id": "bogus"},
            headers={"X-User-Token": token},
        )
        assert response.status_code == 400

        # verify totals unchanged
        choice = svc.get_plot_choice(choice.choice_id)
        assert choice.total_votes == 0

    def test_vote_poll_returns_400_for_unknown_candidate(self, pg_pool):
        from ai_novel.interact.service import InteractService
        from ai_novel.interact.models import CharacterCandidate
        _seed_pg_project()
        svc = InteractService()
        poll = svc.create_character_poll(
            TEST_PROJECT, "2026-W16", "最喜欢谁？",
            [CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好")]
        )
        created = client.post("/api/users")
        user_id = created.json()["data"]["user_id"]
        token = created.json()["data"]["api_token"]
        response = client.post(
            f"/api/polls/{poll.poll_id}/vote",
            json={"user_id": user_id, "candidate_id": "bogus"},
            headers={"X-User-Token": token},
        )
        assert response.status_code == 400

        poll = svc.get_character_poll(poll.poll_id)
        assert poll.total_votes == 0


class TestStatsRoutes:
    def test_get_stats_404(self, pg_pool):
        response = client.get("/api/novels/nonexistent/stats")
        assert response.status_code == 404

    def test_get_stats_success(self, pg_pool):
        _seed_pg_project()
        response = client.get(f"/api/novels/{TEST_PROJECT}/stats")
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["total_chapters"] == 2
        assert data["total_words"] == 5000
        assert data["total_interactions"] == 0
        assert data["total_votes"] == 0


class TestFaultInjection:
    """故障注入回归测试：缺失记录应返回明确错误，而非 500 或静默异常。"""

    def test_missing_project_returns_404(self):
        response = client.get("/api/novels/nonexistent_fault_test/profile")
        assert response.status_code == 404

    def test_missing_chapter_returns_404(self):
        _setup_test_project()
        try:
            response = client.get(f"/api/novels/{TEST_PROJECT}/chapters/999")
            assert response.status_code == 404
        finally:
            _cleanup()

    def test_missing_choice_vote_returns_404(self, pg_pool):
        # Unauthenticated request fails auth first (no resource probing leak).
        unauth = client.post(
            "/api/choices/nonexistent_choice/vote",
            json={"user_id": "u1", "option_id": "a"},
        )
        assert unauth.status_code == 404
        assert unauth.json()["detail"] == "User not found"

        created = client.post("/api/users").json()["data"]
        response = client.post(
            "/api/choices/nonexistent_choice/vote",
            json={"user_id": created["user_id"], "option_id": "a"},
            headers={"X-User-Token": created["api_token"]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "Choice not found"

    def test_missing_poll_vote_returns_404(self, pg_pool):
        unauth = client.post(
            "/api/polls/nonexistent_poll/vote",
            json={"user_id": "u1", "candidate_id": "c1"},
        )
        assert unauth.status_code == 404
        assert unauth.json()["detail"] == "User not found"

        created = client.post("/api/users").json()["data"]
        response = client.post(
            "/api/polls/nonexistent_poll/vote",
            json={"user_id": created["user_id"], "candidate_id": "c1"},
            headers={"X-User-Token": created["api_token"]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "Poll not found"
