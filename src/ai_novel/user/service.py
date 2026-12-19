from __future__ import annotations
from pathlib import Path

from ai_novel.user.models import User, ReadingProgress, UserInteraction, Feedback, PushSubscription
from ai_novel.user.store import UserStore


class UserService:
    def __init__(self, project_dir: Path | str):
        self.store = UserStore(project_dir)

    def get_or_create_user(self, user_id: str) -> User:
        user = self.store.get_user(user_id)
        if user is None:
            user = User(user_id=user_id)
            self.store.save_user(user)
        return user

    def update_progress(self, user_id: str, project_id: str, chapter_seq: int, chapter_title: str, percent: int) -> ReadingProgress:
        progress = ReadingProgress(
            user_id=user_id,
            project_id=project_id,
            current_chapter_seq=chapter_seq,
            current_chapter_title=chapter_title,
            percent=percent,
        )
        self.store.save_progress(progress)
        return progress

    def get_progress(self, user_id: str, project_id: str) -> ReadingProgress | None:
        return self.store.get_progress(user_id, project_id)

    def record_interaction(self, interaction: UserInteraction) -> None:
        self.store.add_interaction(interaction)

    def upsert_interaction(self, interaction: UserInteraction) -> None:
        """Insert or update — one record per user per choice/poll."""
        key_id = interaction.choice_id or interaction.poll_id
        self.store.delete_interaction_by_key(interaction.user_id, interaction.interaction_type, key_id)
        self.store.add_interaction(interaction)

    def list_interactions(self, user_id: str) -> list[UserInteraction]:
        return self.store.list_interactions(user_id)

    def submit_feedback(self, user_id: str, content: str) -> Feedback:
        feedback = Feedback(user_id=user_id, content=content)
        self.store.save_feedback(feedback)
        return feedback

    def set_subscription(self, user_id: str, project_id: str, enabled: bool) -> PushSubscription:
        sub = PushSubscription(user_id=user_id, project_id=project_id, enabled=enabled)
        self.store.save_subscription(sub)
        return sub

    def get_subscription(self, user_id: str, project_id: str) -> PushSubscription | None:
        return self.store.get_subscription(user_id, project_id)
