import os
import secrets
from pathlib import Path

from fastapi import HTTPException

from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.user.models import User
from ai_novel.user.store import UserStore
from ai_novel.utils import safe_join, validate_path_segment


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


def require_novel(project_id: str) -> Path:
    """404 before any repository is built when the novel has no manifest."""
    project_dir = get_project_dir_or_400(project_id)
    if not (project_dir / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="Novel not found")
    return project_dir


def get_interact_service(project_id: str) -> InteractService:
    return InteractService(require_novel(project_id))


def get_interact_store(project_id: str) -> InteractStore:
    return InteractStore(require_novel(project_id))


def require_user(user_id: str, token: str | None) -> User:
    """Bind a request to the reader who holds this user's token."""
    try:
        validate_path_segment(user_id, field_name="user_id")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        user = UserStore(get_workspace_root()).get_user(user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    stored = user.api_token or ""
    given = token or ""
    if not stored or not given or len(stored) != len(given) or not secrets.compare_digest(stored, given):
        raise HTTPException(status_code=401, detail="Invalid user token")
    return user
