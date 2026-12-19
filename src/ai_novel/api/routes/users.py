import json
import logging
import uuid
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from ai_novel.api.dependencies import get_workspace_root, require_user
from ai_novel.user.store import UserStore
from ai_novel.user.models import User, ReadingProgress
from ai_novel.utils import resolve_project_location, validate_path_segment

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_user_store() -> UserStore:
    return UserStore(get_workspace_root())


def _call_store(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/api/users")
def create_user():
    user_store = _get_user_store()
    user = User(user_id=f"u_{uuid.uuid4().hex[:8]}")
    user_store.save_user(user)
    return {
        "code": 0,
        "data": {"user_id": user.user_id, "nickname": user.nickname, "api_token": user.api_token},
        "message": "success",
    }


@router.get("/api/users/{user_id}")
def get_user(user_id: str):
    user_store = _get_user_store()
    user = _call_store(user_store.get_user, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "code": 0,
        "data": {
            "user_id": user.user_id,
            "nickname": user.nickname,
            "joined_at": user.joined_at.isoformat(),
        },
        "message": "success",
    }


class ProgressRequest(BaseModel):
    project_id: str
    chapter_seq: int = Field(ge=0)
    chapter_title: str = ""
    percent: int = Field(default=0, ge=0, le=100)


@router.post("/api/users/{user_id}/progress")
def update_progress(
    user_id: str,
    req: ProgressRequest,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    user_store = _get_user_store()
    try:
        validate_path_segment(req.project_id, field_name="project_id")
        located = resolve_project_location(get_workspace_root(), req.project_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    require_user(user_id, x_user_token)
    project_dir = located[0] if located is not None else None
    canonical_id = located[1] if located is not None else req.project_id
    manifest_path = (project_dir / "manifest.json") if project_dir is not None else None
    if manifest_path is not None and manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("invalid manifest for project %s", req.project_id, exc_info=True)
            raise HTTPException(status_code=500, detail="Invalid project manifest")
        if not isinstance(manifest_data, dict):
            logger.warning("manifest for project %s is not a JSON object", req.project_id)
            raise HTTPException(status_code=500, detail="Invalid project manifest")
        progress_data = manifest_data.get("progress", {})
        if not isinstance(progress_data, dict):
            logger.warning("manifest progress for project %s is invalid", req.project_id)
            raise HTTPException(status_code=500, detail="Invalid project manifest")
        try:
            current_chapter = int(progress_data.get("current_chapter", 0) or 0)
        except (TypeError, ValueError):
            logger.warning("manifest current_chapter for project %s is invalid", req.project_id)
            raise HTTPException(status_code=500, detail="Invalid project manifest")
        if req.chapter_seq > current_chapter:
            raise HTTPException(
                status_code=400,
                detail=f"chapter_seq {req.chapter_seq} exceeds published chapters ({current_chapter})",
            )
        manifest_pid = manifest_data.get("project_id")
        if isinstance(manifest_pid, str) and manifest_pid:
            try:
                validate_path_segment(manifest_pid, field_name="project_id")
            except ValueError:
                pass
            else:
                canonical_id = manifest_pid
    progress = ReadingProgress(
        user_id=user_id,
        project_id=canonical_id,
        current_chapter_seq=req.chapter_seq,
        current_chapter_title=req.chapter_title,
        percent=req.percent,
    )
    _call_store(user_store.save_progress, progress)
    return {"code": 0, "data": None, "message": "success"}


@router.get("/api/users/{user_id}/progress/{project_id}")
def get_progress(
    user_id: str,
    project_id: str,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    user_store = _get_user_store()
    try:
        validate_path_segment(project_id, field_name="project_id")
        located = resolve_project_location(get_workspace_root(), project_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    require_user(user_id, x_user_token)
    canonical_id = located[1] if located is not None else project_id
    progress = _call_store(user_store.get_progress, user_id, canonical_id)
    if progress is None and canonical_id != project_id:
        progress = _call_store(user_store.get_progress, user_id, project_id)
    if not progress:
        return {"code": 0, "data": None, "message": "success"}
    return {
        "code": 0,
        "data": {
            "current_chapter_seq": progress.current_chapter_seq,
            "current_chapter_title": progress.current_chapter_title,
            "percent": progress.percent,
            "last_read_at": progress.last_read_at.isoformat(),
        },
        "message": "success",
    }


@router.get("/api/users/{user_id}/interactions")
def get_interactions(
    user_id: str,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    user_store = _get_user_store()
    require_user(user_id, x_user_token)
    interactions = _call_store(user_store.list_interactions, user_id)
    return {
        "code": 0,
        "data": [
            {
                "type": i.interaction_type,
                "project_id": i.project_id,
                "chapter_seq": i.chapter_seq,
                "status": i.status,
                "created_at": i.created_at.isoformat(),
            }
            for i in interactions
        ],
        "message": "success",
    }
