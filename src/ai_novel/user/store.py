from __future__ import annotations
import logging
from pathlib import Path

from ai_novel.user.models import User, ReadingProgress, UserInteraction, Feedback, PushSubscription
from ai_novel.utils import validate_path_segment
from ai_novel.db.user_repo import UserRepository

logger = logging.getLogger(__name__)


class UserStore:
    def __init__(self, project_dir: Path | str):
        self.root = Path(project_dir)
        # SQLite: platform.db lives in workspace root.
        # If self.root contains manifest.json it's a project dir -> workspace is parent.
        # Otherwise self.root is already the workspace root.
        if (self.root / "manifest.json").exists():
            platform_db = self.root.parent / "platform.db"
        else:
            platform_db = self.root / "platform.db"
        self._db = UserRepository(platform_db)

    def save_user(self, user: User) -> None:
        validate_path_segment(user.user_id, field_name="user_id")
        self._db.save_user(user)

    def get_user(self, user_id: str) -> User | None:
        validate_path_segment(user_id, field_name="user_id")
        return self._db.get_user(user_id)

    def save_progress(self, progress: ReadingProgress) -> None:
        validate_path_segment(progress.user_id, field_name="user_id")
        validate_path_segment(progress.project_id, field_name="project_id")
        self._db.save_progress(progress)

    def get_progress(self, user_id: str, project_id: str) -> ReadingProgress | None:
        validate_path_segment(user_id, field_name="user_id")
        validate_path_segment(project_id, field_name="project_id")
        return self._db.get_progress(user_id, project_id)

    def list_interactions(self, user_id: str) -> list[UserInteraction]:
        validate_path_segment(user_id, field_name="user_id")
        return self._db.list_interactions(user_id)

    def add_interaction(self, interaction: UserInteraction) -> None:
        validate_path_segment(interaction.user_id, field_name="user_id")
        self._db.add_interaction(interaction)

    def delete_interaction_by_key(self, user_id: str, interaction_type: str, key_id: str) -> None:
        self._db.delete_interaction_by_key(user_id, interaction_type, key_id)

    def upsert_interaction(self, interaction: UserInteraction) -> None:
        validate_path_segment(interaction.user_id, field_name="user_id")
        self._db.upsert_interaction(interaction)

    def save_feedback(self, feedback: Feedback) -> None:
        self._db.save_feedback(feedback)

    def save_subscription(self, sub: PushSubscription) -> None:
        validate_path_segment(sub.user_id, field_name="user_id")
        validate_path_segment(sub.project_id, field_name="project_id")
        self._db.save_subscription(sub)

    def get_subscription(self, user_id: str, project_id: str) -> PushSubscription | None:
        validate_path_segment(user_id, field_name="user_id")
        validate_path_segment(project_id, field_name="project_id")
        return self._db.get_subscription(user_id, project_id)
