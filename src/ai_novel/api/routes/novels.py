"""Stateless PostgreSQL-backed novel listing and profile routes."""
from __future__ import annotations

from fastapi import APIRouter

from ai_novel.api.dependencies import require_pg_project
from ai_novel.db.project_repo import ProjectRepository

router = APIRouter()


@router.get("/api/novels")
def list_novels():
    """List all novels stored in PostgreSQL."""
    projects = ProjectRepository().list_all()
    novels = [
        {
            "project_id": project.project_id,
            "title": project.title,
            "synopsis": project.synopsis,
            "tags": project.tags,
            "season": project.season,
            "update_schedule": project.update_schedule,
            "status": project.status,
            "total_chapters": project.progress.get("current_chapter", 0),
            "total_words": project.progress.get("total_published_words", 0),
            "created_at": project.created_at.isoformat() if project.created_at else None,
        }
        for project in projects
    ]
    return {"code": 0, "data": {"novels": novels}, "message": "success"}


@router.get("/api/novels/{project_id}/profile")
def get_novel_profile(project_id: str):
    project = require_pg_project(project_id)
    return {
        "code": 0,
        "data": {
            "novel_id": project.project_id,
            "title": project.title,
            "synopsis": project.synopsis,
            "tags": project.tags,
            "season": project.season,
            "update_schedule": project.update_schedule,
            "status": project.status,
            "total_chapters": project.progress.get("current_chapter", 0),
            "total_words": project.progress.get("total_published_words", 0),
        },
        "message": "success",
    }
