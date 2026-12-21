import logging
import re
import uuid

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from ai_novel.api.dependencies import require_pg_project, require_user
from ai_novel.user.models import ReadingProgress, User
from ai_novel.user.store import UserStore
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_user_store() -> UserStore:
    return UserStore()


def _call_store(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _read_current_chapter(progress: dict) -> int:
    raw = progress.get("current_chapter", 0) if isinstance(progress, dict) else 0
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        logger.warning("invalid current_chapter in project progress: %r", raw)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    return raw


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
    chapter_seq: int = Field(ge=0, le=1_000_000)
    # PostgreSQL text cannot store NUL.
    chapter_title: str = Field(default="", pattern=r"^[^\x00]*$")
    percent: int = Field(default=0, ge=0, le=100)

    @field_validator("chapter_title", mode="before")
    @classmethod
    def _drop_half_characters(cls, value: object) -> object:
        """A client that cuts an emoji in half sends a lone surrogate, which not even an error reply can contain."""
        return re.sub(r"[\ud800-\udfff]", "", value) if isinstance(value, str) else value


@router.post("/api/users/{user_id}/progress")
def update_progress(
    user_id: str,
    req: ProgressRequest,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    # Authenticate strictly before probing project existence.
    require_user(user_id, x_user_token)
    project = require_pg_project(req.project_id)
    current_chapter = _read_current_chapter(project.progress)
    if req.chapter_seq > current_chapter:
        raise HTTPException(
            status_code=400,
            detail=f"chapter_seq {req.chapter_seq} exceeds published chapters ({current_chapter})",
        )
    progress = ReadingProgress(
        user_id=user_id,
        project_id=project.project_id,
        current_chapter_seq=req.chapter_seq,
        current_chapter_title=req.chapter_title,
        percent=req.percent,
    )
    _call_store(_get_user_store().save_progress, progress)
    return {"code": 0, "data": None, "message": "success"}


@router.get("/api/users/{user_id}/progress/{project_id}")
def get_progress(
    user_id: str,
    project_id: str,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    # Authenticate strictly before probing project existence.
    require_user(user_id, x_user_token)
    try:
        validate_path_segment(project_id, field_name="project_id")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    progress = _call_store(_get_user_store().get_progress, user_id, project_id)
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
    require_user(user_id, x_user_token)
    interactions = _call_store(_get_user_store().list_interactions, user_id)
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
