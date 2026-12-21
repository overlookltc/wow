"""Stateless PostgreSQL store wrapping ``UserRepository``."""
from __future__ import annotations

from typing import Any

import psycopg

from ai_novel.db.user_repo import UserRepository
from ai_novel.user.models import (
    Feedback,
    PushSubscription,
    ReadingProgress,
    User,
    UserInteraction,
)
from ai_novel.utils import validate_path_segment


class UserStore:
    """Stateless PostgreSQL store for reader identity and activity."""

    def __init__(self) -> None:
        self._db = UserRepository()

    def save_user(self, user: User, conn: psycopg.Connection[Any] | None = None) -> None:
        validate_path_segment(user.user_id, field_name="user_id")
        self._db.save_user(user, conn=conn)

    def create_user(self, user: User, conn: psycopg.Connection[Any] | None = None) -> bool:
        """Insert a new reader; ``False`` if the id is already taken."""
        validate_path_segment(user.user_id, field_name="user_id")
        return self._db.create_user(user, conn=conn)

    def fill_blank_api_token(self, user_id: str, conn: psycopg.Connection[Any] | None = None) -> None:
        validate_path_segment(user_id, field_name="user_id")
        self._db.fill_blank_api_token(user_id, conn=conn)

    def get_user(self, user_id: str, conn: psycopg.Connection[Any] | None = None) -> User | None:
        validate_path_segment(user_id, field_name="user_id")
        return self._db.get_user(user_id, conn=conn)

    def save_progress(
        self,
        progress: ReadingProgress,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(progress.user_id, field_name="user_id")
        validate_path_segment(progress.project_id, field_name="project_id")
        self._db.save_progress(progress, conn=conn)

    def get_progress(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ReadingProgress | None:
        validate_path_segment(user_id, field_name="user_id")
        validate_path_segment(project_id, field_name="project_id")
        return self._db.get_progress(user_id, project_id, conn=conn)

    def count_project_readers(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        validate_path_segment(project_id, field_name="project_id")
        return self._db.count_project_readers(project_id, conn=conn)

    def list_interactions(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[UserInteraction]:
        validate_path_segment(user_id, field_name="user_id")
        return self._db.list_interactions(user_id, conn=conn)

    def add_interaction(
        self,
        interaction: UserInteraction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(interaction.user_id, field_name="user_id")
        self._db.add_interaction(interaction, conn=conn)

    def delete_interaction_by_key(
        self,
        user_id: str,
        interaction_type: str,
        key_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        self._db.delete_interaction_by_key(user_id, interaction_type, key_id, conn=conn)

    def upsert_interaction(
        self,
        interaction: UserInteraction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(interaction.user_id, field_name="user_id")
        self._db.upsert_interaction(interaction, conn=conn)

    def save_feedback(
        self,
        feedback: Feedback,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        self._db.save_feedback(feedback, conn=conn)

    def save_subscription(
        self,
        sub: PushSubscription,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(sub.user_id, field_name="user_id")
        validate_path_segment(sub.project_id, field_name="project_id")
        self._db.save_subscription(sub, conn=conn)

    def get_subscription(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PushSubscription | None:
        validate_path_segment(user_id, field_name="user_id")
        validate_path_segment(project_id, field_name="project_id")
        return self._db.get_subscription(user_id, project_id, conn=conn)
