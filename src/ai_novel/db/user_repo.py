from __future__ import annotations
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path


from ai_novel.db.connection import DBManager


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_user(conn, user_id: str) -> None:
    """确保用户记录存在于数据库中（共享工具函数）。"""
    conn.execute(
        "INSERT OR IGNORE INTO users (user_id, openid, nickname, api_token, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, user_id, "一个安静的读者", secrets.token_hex(16), _now_iso(), _now_iso()),
    )


def _require_user(conn, user_id: str) -> None:
    row = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        raise ValueError("User not found")


class UserRepository:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        from ai_novel.db.schema import init_platform_db
        init_platform_db(self.db_path)

    # ---- users ----

    def save_user(self, user) -> None:
        from ai_novel.user.models import User
        if not isinstance(user, User):
            raise TypeError(f"expected User, got {type(user).__name__}")
        openid = getattr(user, "openid", None) or user.user_id
        avatar_url = getattr(user, "avatar", "")
        settings_json = json.dumps(getattr(user, "settings", {}) or {}, ensure_ascii=False)
        created_at = getattr(user, "joined_at", None)
        created_at_iso = created_at.isoformat() if created_at else _now_iso()

        with DBManager.transaction(self.db_path) as conn:
            token = getattr(user, "api_token", "") or ""
            if not token:
                row = conn.execute(
                    "SELECT api_token FROM users WHERE user_id = ?",
                    (user.user_id,),
                ).fetchone()
                token = (row["api_token"] if row and row["api_token"] else "") or secrets.token_hex(16)
            user.api_token = token
            conn.execute(
                """
                INSERT INTO users (user_id, openid, nickname, avatar_url, settings_json, api_token, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    nickname=excluded.nickname,
                    avatar_url=excluded.avatar_url,
                    settings_json=excluded.settings_json,
                    api_token=excluded.api_token,
                    updated_at=excluded.updated_at
                """,
                (user.user_id, openid, user.nickname, avatar_url, settings_json, token, created_at_iso, _now_iso()),
            )

    def get_user(self, user_id: str):
        from ai_novel.user.models import User
        conn = DBManager.get(self.db_path)
        row = conn.execute(
            "SELECT user_id, nickname, avatar_url, settings_json, api_token, created_at FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        settings = json.loads(row["settings_json"] or "{}")
        joined_at = datetime.fromisoformat(row["created_at"])
        token = row["api_token"] or ""
        if not token:
            token = secrets.token_hex(16)
            with DBManager.transaction(self.db_path) as write_conn:
                write_conn.execute(
                    "UPDATE users SET api_token = ? WHERE user_id = ? AND (api_token IS NULL OR api_token = '')",
                    (token, user_id),
                )
                stored = write_conn.execute(
                    "SELECT api_token FROM users WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
                token = stored["api_token"] or token
        return User(
            user_id=row["user_id"],
            nickname=row["nickname"] or "一个安静的读者",
            avatar=row["avatar_url"] or "",
            joined_at=joined_at,
            settings=settings,
            api_token=token,
        )

    def _ensure_user(self, conn, user_id: str) -> None:
        _ensure_user(conn, user_id)

    # ---- reading_progress ----

    def save_progress(self, progress) -> None:
        from ai_novel.user.models import ReadingProgress
        if not isinstance(progress, ReadingProgress):
            raise TypeError(f"expected ReadingProgress, got {type(progress).__name__}")
        last_read_at = getattr(progress, "last_read_at", None)
        last_read_iso = last_read_at.isoformat() if last_read_at else _now_iso()

        with DBManager.transaction(self.db_path) as conn:
            _require_user(conn, progress.user_id)
            conn.execute(
                """
                INSERT INTO reading_progress (user_id, project_id, chapter_seq, chapter_title, percent, last_read_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, project_id) DO UPDATE SET
                    chapter_seq=excluded.chapter_seq,
                    chapter_title=excluded.chapter_title,
                    percent=excluded.percent,
                    last_read_at=excluded.last_read_at
                """,
                (
                    progress.user_id,
                    progress.project_id,
                    progress.current_chapter_seq,
                    getattr(progress, "current_chapter_title", ""),
                    getattr(progress, "percent", 0),
                    last_read_iso,
                ),
            )

    def get_progress(self, user_id: str, project_id: str):
        from ai_novel.user.models import ReadingProgress
        conn = DBManager.get(self.db_path)
        row = conn.execute(
            "SELECT user_id, project_id, chapter_seq, chapter_title, percent, last_read_at FROM reading_progress WHERE user_id = ? AND project_id = ?",
            (user_id, project_id),
        ).fetchone()
        if not row:
            return None
        return ReadingProgress(
            user_id=row["user_id"],
            project_id=row["project_id"],
            current_chapter_seq=row["chapter_seq"],
            current_chapter_title=row["chapter_title"] or "",
            percent=row["percent"] or 0,
            last_read_at=datetime.fromisoformat(row["last_read_at"]),
        )

    # ---- interactions ----

    def list_interactions(self, user_id: str) -> list:
        from ai_novel.user.models import UserInteraction
        conn = DBManager.get(self.db_path)
        rows = conn.execute(
            "SELECT user_id, type, data, created_at FROM user_interactions WHERE user_id = ? ORDER BY created_at",
            (user_id,),
        ).fetchall()
        result = []
        for row in rows:
            data = json.loads(row["data"])
            result.append(UserInteraction(
                user_id=row["user_id"],
                interaction_type=data.get("interaction_type", row["type"]),
                project_id=data.get("project_id", ""),
                chapter_seq=data.get("chapter_seq"),
                poll_id=data.get("poll_id", ""),
                choice_id=data.get("choice_id"),
                candidate_id=data.get("candidate_id"),
                created_at=datetime.fromisoformat(row["created_at"]),
                status=data.get("status", "ended"),
            ))
        return result

    def add_interaction(self, interaction) -> None:
        from ai_novel.user.models import UserInteraction
        if not isinstance(interaction, UserInteraction):
            raise TypeError(f"expected UserInteraction, got {type(interaction).__name__}")
        data = {
            "interaction_type": interaction.interaction_type,
            "project_id": interaction.project_id,
            "chapter_seq": interaction.chapter_seq,
            "poll_id": interaction.poll_id,
            "choice_id": interaction.choice_id,
            "candidate_id": interaction.candidate_id,
            "status": interaction.status,
        }
        with DBManager.transaction(self.db_path) as conn:
            self._ensure_user(conn, interaction.user_id)
            conn.execute(
                "INSERT INTO user_interactions (user_id, type, data, created_at) VALUES (?, ?, ?, ?)",
                (interaction.user_id, interaction.interaction_type, json.dumps(data, ensure_ascii=False), _now_iso()),
            )

    def delete_interaction_by_key(self, user_id: str, interaction_type: str, key_id: str) -> None:
        """Delete interaction matching user_id + type + (choice_id or poll_id in data JSON)."""
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "DELETE FROM user_interactions WHERE user_id = ? AND type = ? AND (json_extract(data, '$.choice_id') = ? OR json_extract(data, '$.poll_id') = ?)",
                (user_id, interaction_type, key_id, key_id),
            )

    def upsert_interaction(self, interaction) -> None:
        """Atomically replace a user's interaction for the same choice/poll."""
        from ai_novel.user.models import UserInteraction
        if not isinstance(interaction, UserInteraction):
            raise TypeError(f"expected UserInteraction, got {type(interaction).__name__}")
        key_id = interaction.choice_id or interaction.poll_id
        data = {
            "interaction_type": interaction.interaction_type,
            "project_id": interaction.project_id,
            "chapter_seq": interaction.chapter_seq,
            "poll_id": interaction.poll_id,
            "choice_id": interaction.choice_id,
            "candidate_id": interaction.candidate_id,
            "status": interaction.status,
        }
        with DBManager.transaction(self.db_path) as conn:
            self._ensure_user(conn, interaction.user_id)
            conn.execute(
                "DELETE FROM user_interactions WHERE user_id = ? AND type = ? AND (json_extract(data, '$.choice_id') = ? OR json_extract(data, '$.poll_id') = ?)",
                (interaction.user_id, interaction.interaction_type, key_id, key_id),
            )
            conn.execute(
                "INSERT INTO user_interactions (user_id, type, data, created_at) VALUES (?, ?, ?, ?)",
                (interaction.user_id, interaction.interaction_type, json.dumps(data, ensure_ascii=False), _now_iso()),
            )

    # ---- feedbacks ----

    def save_feedback(self, feedback) -> None:
        from ai_novel.user.models import Feedback
        if not isinstance(feedback, Feedback):
            raise TypeError(f"expected Feedback, got {type(feedback).__name__}")
        with DBManager.transaction(self.db_path) as conn:
            self._ensure_user(conn, feedback.user_id)
            conn.execute(
                "INSERT INTO feedbacks (user_id, project_id, content, created_at) VALUES (?, ?, ?, ?)",
                (feedback.user_id, getattr(feedback, "project_id", None), feedback.content, _now_iso()),
            )

    # ---- subscriptions ----

    def save_subscription(self, sub) -> None:
        from ai_novel.user.models import PushSubscription
        if not isinstance(sub, PushSubscription):
            raise TypeError(f"expected PushSubscription, got {type(sub).__name__}")
        created_at = getattr(sub, "created_at", None)
        created_iso = created_at.isoformat() if created_at else _now_iso()

        with DBManager.transaction(self.db_path) as conn:
            self._ensure_user(conn, sub.user_id)
            conn.execute(
                """
                INSERT INTO subscriptions (user_id, project_id, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, project_id) DO UPDATE SET
                    enabled=excluded.enabled,
                    updated_at=excluded.updated_at
                """,
                (sub.user_id, sub.project_id, 1 if sub.enabled else 0, created_iso, _now_iso()),
            )

    def get_subscription(self, user_id: str, project_id: str):
        from ai_novel.user.models import PushSubscription
        conn = DBManager.get(self.db_path)
        row = conn.execute(
            "SELECT user_id, project_id, enabled, created_at FROM subscriptions WHERE user_id = ? AND project_id = ?",
            (user_id, project_id),
        ).fetchone()
        if not row:
            return None
        return PushSubscription(
            user_id=row["user_id"],
            project_id=row["project_id"],
            enabled=bool(row["enabled"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
