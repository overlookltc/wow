"""Stateless PostgreSQL-backed chapter listing and reader routes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ai_novel.api.dependencies import require_pg_project
from ai_novel.db.chapter_repo import ChapterRecord, ChapterRepository

router = APIRouter()


def _serialize_chapter_summary(chapter: ChapterRecord) -> dict:
    return {
        "chapter_id": chapter.chapter_id,
        "seq": chapter.seq,
        "title": chapter.title,
        "word_count": chapter.word_count,
        "published_at": chapter.published_at.isoformat() if chapter.published_at else "",
    }


def _serialize_chapter_detail(chapter: ChapterRecord) -> dict:
    data = _serialize_chapter_summary(chapter)
    data["body"] = chapter.content
    return data


@router.get("/api/novels/{project_id}/chapters")
def list_chapters(
    project_id: str,
    limit: int | None = Query(default=None, ge=1, le=500),
    offset: int = Query(default=0, ge=0, le=1_000_000),
):
    project = require_pg_project(project_id)
    chapters = ChapterRepository().list_chapters(
        project.project_id,
        published_only=True,
        limit=limit,
        offset=offset,
        include_content=False,
    )
    return {
        "code": 0,
        "data": {"chapters": [_serialize_chapter_summary(ch) for ch in chapters]},
        "message": "success",
    }


@router.get("/api/novels/{project_id}/chapters/latest")
def get_latest_chapter(project_id: str):
    project = require_pg_project(project_id)
    chapter = ChapterRepository().get_latest(project.project_id, published_only=True)
    if chapter is None:
        raise HTTPException(status_code=404, detail="No chapters found")
    return {"code": 0, "data": _serialize_chapter_detail(chapter), "message": "success"}


@router.get("/api/novels/{project_id}/chapters/{chapter_seq}")
def get_chapter(project_id: str, chapter_seq: int):
    project = require_pg_project(project_id)
    if chapter_seq <= 0:
        raise HTTPException(status_code=404, detail="Chapter not found")
    chapter = ChapterRepository().get(project.project_id, chapter_seq, published_only=True)
    if chapter is None:
        raise HTTPException(status_code=404, detail="Chapter not found")
    return {"code": 0, "data": _serialize_chapter_detail(chapter), "message": "success"}
