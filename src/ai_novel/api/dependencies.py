import logging
import os
import secrets
from pathlib import Path

from fastapi import HTTPException

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.models import ProjectManifest
from ai_novel.user.models import User
from ai_novel.user.store import UserStore
from ai_novel.utils import (
    InvalidManifestError,
    resolve_project_location,
    safe_join,
    validate_path_segment,
)

logger = logging.getLogger(__name__)


def get_workspace_root() -> Path:
    """Resolve workspace root dynamically from environment or default."""
    return Path(os.environ.get("AI_NOVEL_WORKSPACE") or "workspace").resolve()


def get_project_dir(project_id: str) -> Path:
    return safe_join(get_workspace_root(), project_id)


def get_project_dir_or_400(project_id: str) -> Path:
    try:
        return safe_join(get_workspace_root(), project_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def resolve_project(project_id: str) -> tuple[Path, str]:
    """Legacy workspace project resolver kept for P3 novels/chapters until migrated."""
    try:
        resolved = resolve_project_location(get_workspace_root(), project_id)
    except InvalidManifestError as exc:
        logger.warning("invalid project manifest for %s: %s", project_id, exc)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if resolved is None:
        raise HTTPException(status_code=404, detail="Novel not found")
    return resolved


def require_novel(project_id: str) -> Path:
    """404 before any legacy repository is built when the novel has no manifest."""
    project_dir, _canonical_id = resolve_project(project_id)
    return project_dir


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
