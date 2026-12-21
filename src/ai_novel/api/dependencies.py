"""Shared FastAPI dependencies backed exclusively by PostgreSQL."""
from __future__ import annotations

import secrets

from fastapi import HTTPException

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.models import ProjectManifest
from ai_novel.user.models import User
from ai_novel.user.store import UserStore
from ai_novel.utils import validate_path_segment


def require_pg_project(project_id: str) -> ProjectManifest:
    """Validate ``project_id`` and load its metadata from PostgreSQL."""
    try:
        validate_path_segment(project_id, field_name="project_id")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    project = ProjectRepository().get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Novel not found")
    return project


def get_interact_service(project_id: str | None = None) -> InteractService:
    if project_id is not None:
        require_pg_project(project_id)
    return InteractService()


def get_interact_store(project_id: str | None = None) -> InteractStore:
    if project_id is not None:
        require_pg_project(project_id)
    return InteractStore()


def require_user(user_id: str, token: str | None) -> User:
    """Bind a request to the reader who holds this user's token."""
    try:
        validate_path_segment(user_id, field_name="user_id")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        user = UserStore().get_user(user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    stored = user.api_token or ""
    given = token or ""
    if not stored or not given or not secrets.compare_digest(
        stored.encode("utf-8"), given.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid user token")
    return user
