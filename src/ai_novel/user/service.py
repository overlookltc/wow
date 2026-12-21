"""Stateless PostgreSQL-backed user service."""
from __future__ import annotations

from typing import Any

import psycopg

from ai_novel.user.models import (
    Feedback,
    PushSubscription,
    ReadingProgress,
    User,
    UserInteraction,
)
from ai_novel.user.store import UserStore


class UserService:
    """Business operations for reader accounts, progress, and interactions."""

    def __init__(self) -> None:
        self.store = UserStore()

    def get_or_create_user(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> User:
        user = self.store.get_user(user_id, conn=conn)
        if user is not None and user.api_token:
            return user
        # Another caller may be doing the same: write only what is missing, then return
        # what is stored, so nobody is handed a token that was overwritten.
        if user is None:
            self.store.create_user(User(user_id=user_id), conn=conn)
        else:
            self.store.fill_blank_api_token(user_id, conn=conn)
        stored = self.store.get_user(user_id, conn=conn)
        if stored is None:
            raise ValueError(f"User '{user_id}' could not be created")
        return stored

    def update_progress(
        self,
        user_id: str,
        project_id: str,
        chapter_seq: int,
        chapter_title: str,
        percent: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ReadingProgress:
        progress = ReadingProgress(
            user_id=user_id,
            project_id=project_id,
            current_chapter_seq=chapter_seq,
            current_chapter_title=chapter_title,
            percent=percent,
        )
        self.store.save_progress(progress, conn=conn)
        return progress

    def get_progress(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ReadingProgress | None:
        return self.store.get_progress(user_id, project_id, conn=conn)

    def record_interaction(
        self,
        interaction: UserInteraction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        self.store.add_interaction(interaction, conn=conn)

    def upsert_interaction(
        self,
        interaction: UserInteraction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Insert or update — one record per user per choice/poll."""
        self.store.upsert_interaction(interaction, conn=conn)

    def list_interactions(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[UserInteraction]:
        return self.store.list_interactions(user_id, conn=conn)

    def submit_feedback(
        self,
        user_id: str,
        content: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> Feedback:
        feedback = Feedback(user_id=user_id, content=content)
        self.store.save_feedback(feedback, conn=conn)
        return feedback

    def set_subscription(
        self,
        user_id: str,
        project_id: str,
        enabled: bool,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PushSubscription:
        sub = PushSubscription(user_id=user_id, project_id=project_id, enabled=enabled)
        self.store.save_subscription(sub, conn=conn)
        return sub

    def get_subscription(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PushSubscription | None:
        return self.store.get_subscription(user_id, project_id, conn=conn)
