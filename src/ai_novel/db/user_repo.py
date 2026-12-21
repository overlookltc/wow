"""PostgreSQL repository for users, reading progress, interactions, feedbacks, and subscriptions."""
from __future__ import annotations

import json
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.utils import DEFAULT_NICKNAME, validate_path_segment


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime | None) -> datetime:
    if value is None:
        return _now_utc()
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _jsonb(value: dict[str, Any]) -> Jsonb:
    if not isinstance(value, dict):
        raise ValueError(f"Expected dict for JSONB column, got {type(value).__name__}.")
    return Jsonb(value, dumps=_strict_json_dumps)


def _interaction_key_name(interaction_type: str) -> str:
    if interaction_type == "plot_choice":
        return "choice_id"
    if interaction_type in ("character_poll", "character_vote"):
        return "poll_id"
    raise ValueError(f"unsupported interaction_type: {interaction_type!r}")


def _require_nonempty_key(key_id: object) -> str:
    if not isinstance(key_id, str) or not key_id.strip():
        raise ValueError("interaction key must not be empty")
    return key_id


def _ensure_user(conn: psycopg.Connection[Any], user_id: str) -> None:
    """Ensure a user row exists inside the current transaction."""
    now = _now_utc()
    conn.execute(
        """
        INSERT INTO users (user_id, openid, nickname, api_token, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT DO NOTHING
        """,
        (user_id, user_id, DEFAULT_NICKNAME, secrets.token_hex(16), now, now),
    )


def _require_user(conn: psycopg.Connection[Any], user_id: str) -> None:
    row = conn.execute("SELECT 1 FROM users WHERE user_id = %s", (user_id,)).fetchone()
    if row is None:
        raise ValueError("User not found")


@contextmanager
def _read_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.connection() as pooled:
        yield pooled


@contextmanager
def _write_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.transaction() as pooled:
        yield pooled


class UserRepository:
    """Stateless PostgreSQL repository for reader identity and activity."""

    # ---- users ----

    def create_user(
        self,
        user,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        """Insert a new reader; return ``False`` and change nothing if the id is taken."""
        from ai_novel.user.models import User

        if not isinstance(user, User):
            raise TypeError(f"expected User, got {type(user).__name__}")
        user.api_token = user.api_token or secrets.token_hex(16)
        with _write_conn(conn) as c:
            # No conflict target: a concurrent insert may hit ``openid`` before ``user_id``.
            row = c.execute(
                """
                INSERT INTO users (
                    user_id, openid, nickname, avatar_url, settings, api_token, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                RETURNING user_id
                """,
                (
                    user.user_id,
                    user.user_id,
                    user.nickname,
                    user.avatar,
                    _jsonb(user.settings),
                    user.api_token,
                    _to_utc(user.joined_at),
                    _now_utc(),
                ),
            ).fetchone()
        return row is not None

    def fill_blank_api_token(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Give a reader without a token one, never replacing a token already handed out."""
        with _write_conn(conn) as c:
            c.execute(
                "UPDATE users SET api_token = %s, updated_at = %s WHERE user_id = %s AND api_token = ''",
                (secrets.token_hex(16), _now_utc(), user_id),
            )

    def save_user(
        self,
        user,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.user.models import User

        if not isinstance(user, User):
            raise TypeError(f"expected User, got {type(user).__name__}")
        openid = getattr(user, "openid", None) or user.user_id
        avatar_url = getattr(user, "avatar", "")
        settings = getattr(user, "settings", {}) or {}
        created_at = _to_utc(getattr(user, "joined_at", None))
        now = _now_utc()

        with _write_conn(conn) as c:
            token = getattr(user, "api_token", "") or ""
            if not token:
                row = c.execute(
                    "SELECT api_token FROM users WHERE user_id = %s",
                    (user.user_id,),
                ).fetchone()
                token = (row["api_token"] if row and row["api_token"] else "") or secrets.token_hex(16)
            user.api_token = token
            c.execute(
                """
                INSERT INTO users (
                    user_id, openid, nickname, avatar_url, settings, api_token, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    nickname = EXCLUDED.nickname,
                    avatar_url = EXCLUDED.avatar_url,
                    settings = EXCLUDED.settings,
                    api_token = EXCLUDED.api_token,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    user.user_id,
                    openid,
                    user.nickname,
                    avatar_url,
                    _jsonb(settings),
                    token,
                    created_at,
                    now,
                ),
            )

    def get_user(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ):
        from ai_novel.user.models import User

        with _read_conn(conn) as c:
            row = c.execute(
                "SELECT user_id, nickname, avatar_url, settings, api_token, created_at "
                "FROM users WHERE user_id = %s",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        raw_settings = row["settings"]
        settings = dict(raw_settings) if isinstance(raw_settings, dict) else {}
        return User(
            user_id=row["user_id"],
            nickname=row["nickname"] or DEFAULT_NICKNAME,
            avatar=row["avatar_url"] or "",
            joined_at=_to_utc(row["created_at"]),
            settings=settings,
            api_token=row["api_token"] or "",
        )

    def _ensure_user(self, conn: psycopg.Connection[Any], user_id: str) -> None:
        _ensure_user(conn, user_id)

    # ---- reading_progress ----

    def save_progress(
        self,
        progress,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.user.models import ReadingProgress

        if not isinstance(progress, ReadingProgress):
            raise TypeError(f"expected ReadingProgress, got {type(progress).__name__}")
        project_id = validate_path_segment(progress.project_id, field_name="project_id")
        last_read_at = _to_utc(getattr(progress, "last_read_at", None))

        with _write_conn(conn) as c:
            _require_user(c, progress.user_id)
            c.execute(
                """
                INSERT INTO reading_progress (
                    user_id, project_id, chapter_seq, chapter_title, percent, last_read_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, project_id) DO UPDATE SET
                    chapter_seq = EXCLUDED.chapter_seq,
                    chapter_title = EXCLUDED.chapter_title,
                    percent = EXCLUDED.percent,
                    last_read_at = EXCLUDED.last_read_at
                """,
                (
                    progress.user_id,
                    project_id,
                    progress.current_chapter_seq,
                    getattr(progress, "current_chapter_title", ""),
                    getattr(progress, "percent", 0),
                    last_read_at,
                ),
            )

    def get_progress(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ):
        from ai_novel.user.models import ReadingProgress

        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT user_id, project_id, chapter_seq, chapter_title, percent, last_read_at
                FROM reading_progress
                WHERE user_id = %s AND project_id = %s
                """,
                (user_id, safe_project_id),
            ).fetchone()
        if row is None:
            return None
        return ReadingProgress(
            user_id=row["user_id"],
            project_id=row["project_id"],
            current_chapter_seq=row["chapter_seq"],
            current_chapter_title=row["chapter_title"] or "",
            percent=row["percent"] or 0,
            last_read_at=_to_utc(row["last_read_at"]),
        )

    def count_project_readers(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                "SELECT COUNT(DISTINCT user_id) AS cnt FROM reading_progress WHERE project_id = %s",
                (safe_project_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    # ---- interactions ----

    def list_interactions(
        self,
        user_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        from ai_novel.user.models import UserInteraction

        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT user_id, type, data, created_at
                FROM user_interactions
                WHERE user_id = %s
                ORDER BY created_at ASC, interaction_id ASC
                """,
                (user_id,),
            ).fetchall()
        result = []
        for row in rows:
            data = row["data"] if isinstance(row["data"], dict) else {}
            result.append(
                UserInteraction(
                    user_id=row["user_id"],
                    interaction_type=data.get("interaction_type", row["type"]),
                    project_id=data.get("project_id", ""),
                    chapter_seq=data.get("chapter_seq"),
                    poll_id=data.get("poll_id", ""),
                    choice_id=data.get("choice_id"),
                    candidate_id=data.get("candidate_id"),
                    created_at=_to_utc(row["created_at"]),
                    status=data.get("status", "ended"),
                )
            )
        return result

    def add_interaction(
        self,
        interaction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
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
        created_at = _to_utc(interaction.created_at)
        with _write_conn(conn) as c:
            _ensure_user(c, interaction.user_id)
            c.execute(
                "INSERT INTO user_interactions (user_id, type, data, created_at) "
                "VALUES (%s, %s, %s, %s)",
                (interaction.user_id, interaction.interaction_type, _jsonb(data), created_at),
            )

    def delete_interaction_by_key(
        self,
        user_id: str,
        interaction_type: str,
        key_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Delete interaction matching user_id + type + JSONB choice_id/poll_id."""
        key_id = _require_nonempty_key(key_id)
        key_name = _interaction_key_name(interaction_type)
        with _write_conn(conn) as c:
            c.execute(
                """
                DELETE FROM user_interactions
                WHERE user_id = %s AND type = %s AND data ->> %s = %s
                """,
                (user_id, interaction_type, key_name, key_id),
            )

    def upsert_interaction(
        self,
        interaction,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Atomically replace a user's interaction for the same choice/poll."""
        from ai_novel.user.models import UserInteraction

        if not isinstance(interaction, UserInteraction):
            raise TypeError(f"expected UserInteraction, got {type(interaction).__name__}")
        key_name = _interaction_key_name(interaction.interaction_type)
        raw_key = interaction.choice_id if key_name == "choice_id" else interaction.poll_id
        key_id = _require_nonempty_key(raw_key)
        data = {
            "interaction_type": interaction.interaction_type,
            "project_id": interaction.project_id,
            "chapter_seq": interaction.chapter_seq,
            "poll_id": interaction.poll_id,
            "choice_id": interaction.choice_id,
            "candidate_id": interaction.candidate_id,
            "status": interaction.status,
        }
        created_at = _to_utc(interaction.created_at)
        with _write_conn(conn) as c:
            _ensure_user(c, interaction.user_id)
            c.execute(
                """
                DELETE FROM user_interactions
                WHERE user_id = %s AND type = %s AND data ->> %s = %s
                """,
                (interaction.user_id, interaction.interaction_type, key_name, key_id),
            )
            c.execute(
                "INSERT INTO user_interactions (user_id, type, data, created_at) "
                "VALUES (%s, %s, %s, %s)",
                (interaction.user_id, interaction.interaction_type, _jsonb(data), created_at),
            )

    # ---- feedbacks ----

    def save_feedback(
        self,
        feedback,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.user.models import Feedback

        if not isinstance(feedback, Feedback):
            raise TypeError(f"expected Feedback, got {type(feedback).__name__}")
        created_at = _to_utc(getattr(feedback, "created_at", None))
        project_id = getattr(feedback, "project_id", None)
        if project_id is not None:
            project_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            _ensure_user(c, feedback.user_id)
            c.execute(
                "INSERT INTO feedbacks (user_id, project_id, content, created_at) "
                "VALUES (%s, %s, %s, %s)",
                (feedback.user_id, project_id, feedback.content, created_at),
            )

    # ---- subscriptions ----

    def save_subscription(
        self,
        sub,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.user.models import PushSubscription

        if not isinstance(sub, PushSubscription):
            raise TypeError(f"expected PushSubscription, got {type(sub).__name__}")
        project_id = validate_path_segment(sub.project_id, field_name="project_id")
        created_at = _to_utc(getattr(sub, "created_at", None))
        now = _now_utc()

        with _write_conn(conn) as c:
            _ensure_user(c, sub.user_id)
            c.execute(
                """
                INSERT INTO subscriptions (user_id, project_id, enabled, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, project_id) DO UPDATE SET
                    enabled = EXCLUDED.enabled,
                    updated_at = EXCLUDED.updated_at
                """,
                (sub.user_id, project_id, bool(sub.enabled), created_at, now),
            )

    def get_subscription(
        self,
        user_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ):
        from ai_novel.user.models import PushSubscription

        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT user_id, project_id, enabled, created_at
                FROM subscriptions
                WHERE user_id = %s AND project_id = %s
                """,
                (user_id, safe_project_id),
            ).fetchone()
        if row is None:
            return None
        return PushSubscription(
            user_id=row["user_id"],
            project_id=row["project_id"],
            enabled=bool(row["enabled"]),
            created_at=_to_utc(row["created_at"]),
        )
