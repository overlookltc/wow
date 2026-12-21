"""Stage P3-1 behavioral tests for ChapterRepository, Markdown export, novels/chapters API, and poll concurrency."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.db.chapter_repo import (
    ChapterRecord,
    ChapterRepository,
    export_project_chapters,
    render_chapter_markdown,
)
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.user.models import User
from ai_novel.user.store import UserStore
from ai_novel.utils import parse_frontmatter


def _seed_project(
    project_id: str,
    *,
    title: str = "长风万里",
    status: str = "serializing",
    current_chapter: int = 0,
    total_words: int = 0,
) -> ProjectManifest:
    return ProjectRepository().create(
        ProjectManifest(
            project_id=project_id,
            status=status,
            title=title,
            genre="科幻",
            synopsis="一部无状态测试小说。",
            tags=["科幻", "悬疑"],
            season="第一季",
            update_schedule="日更",
            created_at=datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc),
            progress={
                "current_chapter": current_chapter,
                "total_published_words": total_words,
            },
        )
    )


def _chapter(
    project_id: str,
    seq: int,
    *,
    chapter_id: str | None = None,
    title: str | None = None,
    content: str = "正文内容。",
    word_count: int = 100,
    status: str = "published",
    fallbacks: list[str] | None = None,
    published_at: datetime | None = None,
) -> ChapterRecord:
    return ChapterRecord(
        project_id=project_id,
        seq=seq,
        chapter_id=chapter_id or f"CH_{seq:03d}",
        title=title if title is not None else f"第{seq}章",
        content=content,
        word_count=word_count,
        status=status,
        fallbacks=fallbacks if fallbacks is not None else [],
        published_at=published_at or datetime(2026, 12, 1 + seq, 12, 0, tzinfo=timezone.utc),
    )


def test_chapter_repo_crud_pagination_word_count_and_delete(pg_pool):
    _seed_project("p_crud")
    repo = ChapterRepository()

    ch1 = repo.save(_chapter("p_crud", 1, title="启程", content="星海启程。", word_count=1200))
    assert ch1.seq == 1
    assert ch1.published_at.tzinfo == timezone.utc

    # Duplicate save on same (project_id, seq) fails loudly.
    with pytest.raises(psycopg.errors.UniqueViolation):
        repo.save(_chapter("p_crud", 1, title="重复", word_count=10))

    # Upsert replaces content/title/word_count.
    updated = repo.upsert(_chapter("p_crud", 1, title="启程（修订）", content="修订后的星海。", word_count=1300))
    assert updated.title == "启程（修订）"
    assert updated.word_count == 1300

    # Non-UTC aware datetime is normalized to UTC.
    london_plus_2 = timezone(timedelta(hours=2))
    ch2 = repo.save(
        _chapter(
            "p_crud",
            2,
            title="航行",
            content="穿过虫洞。",
            word_count=1500,
            published_at=datetime(2026, 12, 5, 10, 0, tzinfo=london_plus_2),
        )
    )
    assert ch2.published_at == datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)

    # Draft chapter is hidden when published_only=True.
    repo.save(_chapter("p_crud", 3, title="草稿", content="未发布。", word_count=900, status="draft"))
    assert repo.get("p_crud", 3, published_only=True) is None
    assert repo.get("p_crud", 3, published_only=False) is not None
    assert repo.get_latest("p_crud", published_only=True).seq == 2
    assert repo.get_latest("p_crud", published_only=False).seq == 3

    # Pagination and include_content toggle.
    all_pub = repo.list_chapters("p_crud", published_only=True)
    assert [c.seq for c in all_pub] == [1, 2]
    page = repo.list_chapters("p_crud", published_only=True, limit=1, offset=1, include_content=False)
    assert len(page) == 1
    assert page[0].seq == 2
    assert page[0].content == ""

    assert repo.count_words("p_crud", published_only=True) == 2800
    assert repo.count_words("p_crud", published_only=False) == 3700

    # Delete returns True once and False thereafter.
    assert repo.delete("p_crud", 3) is True
    assert repo.delete("p_crud", 3) is False
    assert repo.get("p_crud", 3, published_only=False) is None


def test_chapter_repo_validates_inputs(pg_pool):
    _seed_project("p_val")
    repo = ChapterRepository()

    with pytest.raises(ValueError):
        repo.save(_chapter("../bad", 1))
    with pytest.raises(ValueError):
        repo.save(_chapter("p_val", 0))
    with pytest.raises(ValueError):
        repo.save(_chapter("p_val", True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repo.save(_chapter("p_val", 1, word_count=-1))
    with pytest.raises(ValueError):
        repo.save(_chapter("p_val", 1, word_count=False))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repo.save(_chapter("p_val", 1, status="archived"))
    with pytest.raises(ValueError):
        repo.list_chapters("p_val", limit=-1)
    with pytest.raises(ValueError):
        repo.list_chapters("p_val", offset=-1)


def test_chapter_repo_conn_injection_and_read_only_selects(pg_pool):
    _seed_project("p_tx")
    repo = ChapterRepository()

    # Rollback on caller transaction leaves zero persisted rows.
    with pytest.raises(RuntimeError, match="abort"):
        with pg_pool.transaction() as conn:
            repo.save(_chapter("p_tx", 1, title="回滚章"), conn=conn)
            assert repo.get("p_tx", 1, conn=conn) is not None
            raise RuntimeError("abort")

    assert repo.get("p_tx", 1) is None

    # Read methods never assign a write transaction id.
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT pg_current_xact_id_if_assigned() AS xid").fetchone()["xid"] is None
        _ = repo.list_chapters("p_tx", conn=conn)
        _ = repo.get("p_tx", 1, conn=conn)
        _ = repo.get_latest("p_tx", conn=conn)
        _ = repo.count_words("p_tx", conn=conn)
        assert conn.execute("SELECT pg_current_xact_id_if_assigned() AS xid").fetchone()["xid"] is None


def test_render_chapter_markdown_sanitizes_headers_and_round_trips():
    record = _chapter(
        "p_md",
        7,
        title="裂隙\r\nstatus: draft\ninjected: true",
        content="第一段。\n\n--- 分隔线非 frontmatter ---\n第二段。",
        word_count=2048,
        status="published",
        fallbacks=["N6\nfake: yes", "N5"],
        published_at=datetime(2026, 12, 20, 15, 30, tzinfo=timezone.utc),
    )
    rendered = render_chapter_markdown(record)
    meta, body = parse_frontmatter(rendered)

    assert meta["chapter_id"] == "CH_007"
    assert meta["title"] == "裂隙 status: draft injected: true"
    assert "\n" not in meta["title"] and "\r" not in meta["title"]
    assert "injected" not in meta
    assert meta["status"] == "published"
    assert meta["word_count"] == "2048"
    assert meta["published_at"] == "2026-12-20T15:30:00+00:00"
    assert meta["fallbacks"] == "N5, N6 fake: yes"
    assert body == "第一段。\n\n--- 分隔线非 frontmatter ---\n第二段。"


def test_export_project_chapters_exports_only_published_and_guards_errors(pg_pool, tmp_path: Path):
    with pytest.raises(LookupError):
        export_project_chapters("no_such_project", tmp_path / "out")

    _seed_project("p_empty")
    assert export_project_chapters("p_empty", tmp_path / "empty_out") == []
    assert not (tmp_path / "empty_out").exists()

    _seed_project("p_exp")
    repo = ChapterRepository()
    repo.save(
        _chapter(
            "p_exp",
            1,
            chapter_id="CH_1",
            title="序幕\nstatus: draft",
            content="正文一。",
            word_count=500,
            fallbacks=["N4"],
        )
    )
    repo.save(_chapter("p_exp", 2, title="草稿章", content="不应导出。", status="draft"))
    repo.save(_chapter("p_exp", 3, title="终幕", content="正文三。", word_count=600))

    out_dir = tmp_path / "exported"
    written = export_project_chapters("p_exp", out_dir)
    assert [p.name for p in written] == ["CH_001.md", "CH_003.md"]
    assert not (out_dir / "CH_002.md").exists()

    meta1, body1 = parse_frontmatter((out_dir / "CH_001.md").read_text(encoding="utf-8"))
    assert meta1["chapter_id"] == "CH_1"
    assert meta1["title"] == "序幕 status: draft"
    assert meta1["status"] == "published"
    assert meta1["word_count"] == "500"
    assert meta1["fallbacks"] == "N4"
    assert body1 == "正文一。"

    # Refuse symlink export directory.
    link_dir = tmp_path / "link_out"
    link_dir.symlink_to(out_dir)
    with pytest.raises(ValueError, match="symlink"):
        export_project_chapters("p_exp", link_dir)

    # Refuse overwriting a symlink file.
    secret = tmp_path / "secret.txt"
    secret.write_text("do not touch", encoding="utf-8")
    sym_out = tmp_path / "sym_out"
    sym_out.mkdir()
    (sym_out / "CH_001.md").symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        export_project_chapters("p_exp", sym_out)
    assert secret.read_text(encoding="utf-8") == "do not touch"


def test_novels_and_chapters_api_stateless_pagination_and_draft_isolation(pg_pool, tmp_path: Path, monkeypatch):
    # Point workspace at an empty dir to prove API routes never read disk.
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(empty_ws))

    _seed_project("p_alpha", title="阿尔法", current_chapter=3, total_words=3300)
    _seed_project("p_beta", title="贝塔", current_chapter=0, total_words=0)

    repo = ChapterRepository()
    repo.save(_chapter("p_alpha", 1, title="第一章", content="一的正文", word_count=1000))
    repo.save(_chapter("p_alpha", 2, title="第二章", content="二的正文", word_count=1100))
    repo.save(_chapter("p_alpha", 3, title="第三章", content="三的正文", word_count=1200))
    repo.save(_chapter("p_alpha", 4, title="第四章草稿", content="绝密草稿", word_count=999, status="draft"))

    client = TestClient(app)

    novels = client.get("/api/novels")
    assert novels.status_code == 200
    items = novels.json()["data"]["novels"]
    assert [n["project_id"] for n in items] == ["p_alpha", "p_beta"]
    assert items[0]["total_chapters"] == 3
    assert items[0]["total_words"] == 3300

    profile = client.get("/api/novels/p_alpha/profile")
    assert profile.status_code == 200
    assert profile.json()["data"]["novel_id"] == "p_alpha"
    assert profile.json()["data"]["title"] == "阿尔法"

    # Default list returns all published chapters (excluding draft ch4).
    all_ch = client.get("/api/novels/p_alpha/chapters")
    assert all_ch.status_code == 200
    ch_list = all_ch.json()["data"]["chapters"]
    assert [c["seq"] for c in ch_list] == [1, 2, 3]
    assert "body" not in ch_list[0]

    # Paginated list respects limit & offset.
    paged = client.get("/api/novels/p_alpha/chapters?limit=2&offset=1")
    assert paged.status_code == 200
    assert [c["seq"] for c in paged.json()["data"]["chapters"]] == [2, 3]

    # Invalid pagination parameters rejected by FastAPI validation.
    assert client.get("/api/novels/p_alpha/chapters?limit=0").status_code == 422
    assert client.get("/api/novels/p_alpha/chapters?offset=-1").status_code == 422

    # Latest returns ch3 (not draft ch4).
    latest = client.get("/api/novels/p_alpha/chapters/latest")
    assert latest.status_code == 200
    assert latest.json()["data"]["seq"] == 3
    assert latest.json()["data"]["body"] == "三的正文"

    # Draft ch4 and seq <= 0 return 404.
    assert client.get("/api/novels/p_alpha/chapters/4").status_code == 404
    assert client.get("/api/novels/p_alpha/chapters/0").status_code == 404
    assert client.get("/api/novels/p_alpha/chapters/-2").status_code == 404

    # Project with no published chapters returns [] and 404 on /latest.
    assert client.get("/api/novels/p_beta/chapters").json()["data"]["chapters"] == []
    assert client.get("/api/novels/p_beta/chapters/latest").status_code == 404

    # Confirm empty workspace remained untouched.
    assert list(empty_ws.iterdir()) == []


def test_concurrent_create_poll_and_vote_no_deadlock(pg_pool):
    _seed_project("p_no_deadlock")
    user_store = UserStore()
    user_ids = [f"u_{i}" for i in range(6)]
    for uid in user_ids:
        user_store.save_user(User(user_id=uid))

    svc = InteractService()
    initial_poll = svc.create_character_poll(
        "p_no_deadlock",
        "2026-W01",
        "初始角色",
        [
            CharacterCandidate(candidate_id="c1", name="甲", role="主角", quote=""),
            CharacterCandidate(candidate_id="c2", name="乙", role="配角", quote=""),
        ],
    )

    errors: list[BaseException] = []
    barrier = threading.Barrier(len(user_ids) + 2)

    def creator(idx: int) -> None:
        try:
            barrier.wait(timeout=5)
            for round_idx in range(5):
                svc.create_character_poll(
                    "p_no_deadlock",
                    f"2026-W{10 + idx * 10 + round_idx}",
                    f"Q-{idx}-{round_idx}",
                    [
                        CharacterCandidate(candidate_id="c1", name="甲", role="主角", quote=""),
                        CharacterCandidate(candidate_id="c2", name="乙", role="配角", quote=""),
                    ],
                )
        except BaseException as exc:
            errors.append(exc)

    def voter(user_id: str) -> None:
        try:
            barrier.wait(timeout=5)
            for round_idx in range(10):
                try:
                    svc.vote_character_poll(
                        user_id,
                        initial_poll.poll_id,
                        "c1" if round_idx % 2 == 0 else "c2",
                    )
                except ValueError:
                    # Expected once the initial poll is closed by a concurrent creator.
                    pass
        except BaseException as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=len(user_ids) + 2) as pool:
        futs = [pool.submit(creator, i) for i in range(2)]
        futs.extend(pool.submit(voter, uid) for uid in user_ids)
        for fut in futs:
            fut.result()

    assert errors == [], f"Unexpected concurrency errors (possible deadlock): {errors}"
    polls = svc.list_character_polls("p_no_deadlock")
    assert len(polls) == 11
    active = [p for p in polls if p.status == "active"]
    assert len(active) == 1
