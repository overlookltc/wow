from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from ai_novel.utils import DEFAULT_NICKNAME


class User(BaseModel):
    user_id: str
    nickname: str = DEFAULT_NICKNAME
    avatar: str = ""
    joined_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    settings: dict[str, Any] = Field(default_factory=dict)
    api_token: str = ""


class ReadingProgress(BaseModel):
    user_id: str
    project_id: str
    current_chapter_seq: int
    current_chapter_title: str = ""
    percent: int = 0
    last_read_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UserInteraction(BaseModel):
    user_id: str
    interaction_type: Literal["plot_choice", "character_vote"]
    project_id: str
    chapter_seq: Optional[int] = None
    poll_id: str = ""
    choice_id: Optional[str] = None
    candidate_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "ongoing"


class Feedback(BaseModel):
    user_id: str
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PushSubscription(BaseModel):
    user_id: str
    project_id: str
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
