"""
生产级后端 API 冒烟测试

模拟本地生产环境：
- 通过 PostgreSQL Repository/Service 公共 API 创建完整数据
- 验证所有关键接口的响应契约
"""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.user.service import UserService
from ai_novel.user.store import UserStore
from tests._pg_helpers import create_chapter, create_project


@pytest.fixture
def prod_project(pg_pool):
    """创建一个完整的 PostgreSQL 项目种子数据。"""
    pid = "prod_test_novel"
    create_project(
        pid,
        status="serializing",
        title="生产测试小说",
        genre="悬疑",
        synopsis="一个关于测试的故事。",
        tags=["悬疑", "文艺"],
        season="第一季",
        update_schedule="每周一更",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 2, "total_published_words": 5000},
    )
    create_chapter(
        pid,
        seq=1,
        title="第一章 序",
        content="这是第一章的正文内容。",
        word_count=1200,
        status="published",
        published_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    create_chapter(
        pid,
        seq=2,
        title="第二章 开端",
        content="这是第二章的正文内容。",
        word_count=1500,
        status="published",
        published_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )

    interact = InteractService()
    opts = [
        PlotOption(option_id="opt_a", label="选择A", title="推开那扇门", description="她走向门...", hint="→ 进入重逢篇"),
        PlotOption(option_id="opt_b", label="选择B", title="留在原地", description="她停下脚步...", hint="→ 进入释然篇"),
    ]
    interact.create_plot_choice(
        project_id=pid,
        chapter_seq=2,
        chapter_title="第二章 开端",
        question="她该推开门吗？",
        description="林晚舟站在雨夜的门前",
        options=opts,
        deadline_days=7,
    )

    candidates = [
        CharacterCandidate(candidate_id="c1", name="林晚舟", role="主角", quote="不是寻找她，是寻找自己。", avatar_gradient=["#8B7355", "#A0937B"]),
        CharacterCandidate(candidate_id="c2", name="苏迟", role="配角", quote="门外有一把旧伞。", avatar_gradient=["#6B7B6B", "#8A9A8A"]),
    ]
    interact.create_character_poll(project_id=pid, week_label="2026-W17", question="谁的命运最让你牵挂？", candidates=candidates)

    return pid


@pytest.fixture
def prod_user(pg_pool, prod_project):
    """创建一个用户并提交阅读进度。"""
    svc = UserService()
    uid = "prod_test_user"
    svc.get_or_create_user(uid)
    svc.update_progress(uid, prod_project, 1, "第一章 序", 50)
    return uid


@pytest.fixture
def api_client():
    from ai_novel.api.server import app
    return TestClient(app)


class TestHealth:
    def test_health(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestNovelProfile:
    def test_get_profile(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/profile")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["title"] == "生产测试小说"
        assert data["data"]["status"] == "serializing"
        assert data["data"]["total_chapters"] == 2
        assert "悬疑" in data["data"]["tags"]

    def test_get_profile_404(self, api_client, pg_pool):
        resp = api_client.get("/api/novels/nonexistent/profile")
        assert resp.status_code == 404


class TestChapters:
    def test_list_chapters(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/chapters")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        chapters = data["data"]["chapters"]
        assert len(chapters) == 2
        assert chapters[0]["title"] == "第一章 序"
        assert chapters[0]["published_at"] != ""

    def test_latest_chapter(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/chapters/latest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["title"] == "第二章 开端"
        assert data["data"]["body"] != ""

    def test_get_chapter_by_seq(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/chapters/1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["seq"] == 1
        assert "正文内容" in data["data"]["body"]


class TestChoices:
    def test_get_current_choice(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/choices/current")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"] is not None
        assert data["data"]["question"] == "她该推开门吗？"
        assert len(data["data"]["options"]) == 2

    def test_vote_choice(self, api_client, prod_project, prod_user):
        resp = api_client.get(f"/api/novels/{prod_project}/choices/current")
        choice_id = resp.json()["data"]["choice_id"]

        token = UserStore().get_user(prod_user).api_token
        resp = api_client.post(
            f"/api/choices/{choice_id}/vote",
            json={"user_id": prod_user, "option_id": "opt_a"},
            headers={"X-User-Token": token},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["total_votes"] == 1


class TestPolls:
    def test_get_current_poll(self, api_client, prod_project):
        resp = api_client.get(f"/api/novels/{prod_project}/polls/current")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"] is not None
        assert "命运" in data["data"]["question"]
        assert len(data["data"]["candidates"]) == 2

    def test_vote_poll(self, api_client, prod_project, prod_user):
        resp = api_client.get(f"/api/novels/{prod_project}/polls/current")
        poll_id = resp.json()["data"]["poll_id"]

        token = UserStore().get_user(prod_user).api_token
        resp = api_client.post(
            f"/api/polls/{poll_id}/vote",
            json={"user_id": prod_user, "candidate_id": "c1"},
            headers={"X-User-Token": token},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["total_votes"] == 1


class TestUsers:
    def test_create_and_get_user(self, api_client, pg_pool):
        resp = api_client.post("/api/users")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        user_id = data["data"]["user_id"]
        assert user_id != ""

        resp = api_client.get(f"/api/users/{user_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["user_id"] == user_id

    def test_progress_write_read(self, api_client, prod_project, prod_user):
        token = UserStore().get_user(prod_user).api_token
        headers = {"X-User-Token": token}
        resp = api_client.post(
            f"/api/users/{prod_user}/progress",
            json={
                "project_id": prod_project,
                "chapter_seq": 1,
                "chapter_title": "第一章 序",
                "percent": 80,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["code"] == 0

        resp = api_client.get(f"/api/users/{prod_user}/progress/{prod_project}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == 0
        assert data["data"]["current_chapter_seq"] == 1
        assert data["data"]["percent"] == 80

    def test_user_not_found(self, api_client, pg_pool):
        resp = api_client.get("/api/users/nonexistent_user")
        assert resp.status_code == 404


class TestInteractions:
    def test_interactions_empty(self, api_client, prod_user):
        token = UserStore().get_user(prod_user).api_token
        resp = api_client.get(f"/api/users/{prod_user}/interactions", headers={"X-User-Token": token})
        assert resp.status_code == 200
        assert resp.json()["code"] == 0
        assert isinstance(resp.json()["data"], list)
