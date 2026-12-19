from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal, Optional
from pydantic import BaseModel, Field


class PlotOption(BaseModel):
    option_id: str
    label: str
    title: str
    description: str
    hint: str
    vote_count: int = 0


class PlotChoice(BaseModel):
    choice_id: str
    project_id: str
    chapter_seq: int
    chapter_title: str
    question: str
    description: str
    deadline: datetime
    options: list[PlotOption]
    total_votes: int = 0
    status: Literal["active", "closed", "resolved"] = "active"
    winner_option_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CharacterCandidate(BaseModel):
    candidate_id: str
    name: str
    role: str
    quote: str
    avatar_gradient: list[str] = Field(default_factory=list)
    vote_count: int = 0


class CharacterPoll(BaseModel):
    poll_id: str
    project_id: str
    week_label: str
    question: str
    description: str
    candidates: list[CharacterCandidate]
    total_votes: int = 0
    status: Literal["active", "closed"] = "active"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    closed_at: Optional[datetime] = None


class VoteRecord(BaseModel):
    vote_id: str
    user_id: str
    poll_type: Literal["plot_choice", "character_poll"]
    poll_id: str
    option_id: Optional[str] = None
    candidate_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
