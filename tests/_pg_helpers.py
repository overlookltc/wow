"""Shared PostgreSQL test helpers for Stage P5-B test suites."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ai_novel.db.chapter_repo import ChapterRecord, ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.l2_store import L2Store, _DEFAULT_MODULE_SPECS
from ai_novel.models import ProjectManifest
from ai_novel.user.models import User
from ai_novel.user.store import UserStore


def create_project(
    project_id: str = "test_proj",
    *,
    status: str = "serializing",
    title: str = "测试小说",
    genre: str = "玄幻",
    synopsis: str = "",
    tags: list[str] | None = None,
    season: str = "第一季",
    update_schedule: str = "每周一更",
    schedule: dict[str, Any] | None = None,
    progress: dict[str, Any] | None = None,
    quality_gate: dict[str, Any] | None = None,
    created_at: datetime | None = None,
    confirmed_at: datetime | None = None,
    seed_l2: bool = False,
) -> ProjectManifest:
    """Insert or return a project row in PostgreSQL and optionally seed default L2 modules."""
    repo = ProjectRepository()
    existing = repo.get(project_id)
    if existing is None:
        manifest = ProjectManifest(
            project_id=project_id,
            status=status,
            title=title,
            genre=genre,
            synopsis=synopsis,
            tags=list(tags or []),
            season=season,
            update_schedule=update_schedule,
            schedule=dict(schedule or {}),
            progress=dict(progress or {}),
            quality_gate=dict(quality_gate or {}),
            created_at=created_at or datetime.now(timezone.utc),
            confirmed_at=confirmed_at,
        )
        existing = repo.create(manifest)
    if seed_l2:
        seed_default_l2(project_id)
    return existing


def seed_default_l2(project_id: str) -> None:
    """Seed all default L2 modules if missing."""
    store = L2Store(project_id)
    for spec in _DEFAULT_MODULE_SPECS:
        name = spec["name"]
        if not store.exists(name):
            store.write_module(name, dict(spec["default"]))


def create_chapter(
    project_id: str,
    seq: int = 1,
    *,
    title: str | None = None,
    content: str = "正文内容",
    word_count: int | None = None,
    status: str = "published",
    fallbacks: list[str] | None = None,
    published_at: datetime | None = None,
) -> ChapterRecord:
    """Insert a chapter row in PostgreSQL (creating the project if missing)."""
    create_project(project_id)
    chapter_id = f"CH_{seq:03d}"
    record = ChapterRecord(
        project_id=project_id,
        seq=seq,
        chapter_id=chapter_id,
        title=title if title is not None else f"第{seq}章",
        content=content,
        word_count=word_count if word_count is not None else len(content),
        status=status,
        fallbacks=list(fallbacks or []),
        published_at=published_at or datetime.now(timezone.utc),
    )
    return ChapterRepository().upsert(record)


def register_pg_users(*user_ids: str) -> None:
    """Create readers in PostgreSQL the way the API does."""
    store = UserStore()
    for user_id in user_ids:
        store.save_user(User(user_id=user_id))
