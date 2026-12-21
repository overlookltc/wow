from pathlib import Path

from filelock import FileLock, Timeout

from ai_novel.db.connection import DBManager

PLATFORM_SCHEMA = """
-- 用户主表
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    openid TEXT UNIQUE,
    nickname TEXT,
    avatar_url TEXT,
    settings_json TEXT DEFAULT '{}',
    api_token TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 阅读进度
CREATE TABLE IF NOT EXISTS reading_progress (
    user_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    chapter_seq INTEGER DEFAULT 0,
    chapter_title TEXT DEFAULT '',
    percent INTEGER DEFAULT 0,
    last_read_at TIMESTAMP,
    PRIMARY KEY (user_id, project_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 剧情抉择投票（一人一抉择一票）
CREATE TABLE IF NOT EXISTS plot_votes (
    vote_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    choice_id TEXT NOT NULL,
    option_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    voted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(user_id, choice_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 角色投票（一人一 poll 一票）
CREATE TABLE IF NOT EXISTS character_votes (
    vote_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    poll_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    voted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(user_id, poll_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 订阅关系
CREATE TABLE IF NOT EXISTS subscriptions (
    user_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    enabled INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, project_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 用户反馈
CREATE TABLE IF NOT EXISTS feedbacks (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    project_id TEXT,
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 互动记录（通用事件流）
CREATE TABLE IF NOT EXISTS user_interactions (
    interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    type TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_plot_votes_choice ON plot_votes(choice_id);
CREATE INDEX IF NOT EXISTS idx_plot_votes_project ON plot_votes(project_id);
CREATE INDEX IF NOT EXISTS idx_char_votes_poll ON character_votes(poll_id);
CREATE INDEX IF NOT EXISTS idx_char_votes_project ON character_votes(project_id);
CREATE INDEX IF NOT EXISTS idx_interactions_user ON user_interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_feedbacks_user ON feedbacks(user_id);

-- 自动更新 updated_at 触发器
CREATE TRIGGER IF NOT EXISTS trg_users_updated_at
AFTER UPDATE ON users
BEGIN
    UPDATE users SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now') WHERE user_id = NEW.user_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_reading_progress_updated_at
AFTER UPDATE ON reading_progress
WHEN NEW.last_read_at IS NULL OR NEW.last_read_at = OLD.last_read_at
BEGIN
    UPDATE reading_progress SET last_read_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
    WHERE user_id = NEW.user_id AND project_id = NEW.project_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_subscriptions_updated_at
AFTER UPDATE ON subscriptions
BEGIN
    UPDATE subscriptions SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
    WHERE user_id = NEW.user_id AND project_id = NEW.project_id;
END;
"""

PROJECT_SCHEMA = """
-- 剧情抉择
CREATE TABLE IF NOT EXISTS plot_choices (
    choice_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    chapter_seq INTEGER NOT NULL,
    chapter_title TEXT,
    question TEXT NOT NULL,
    description TEXT,
    status TEXT DEFAULT 'active',
    deadline TIMESTAMP,
    total_votes INTEGER DEFAULT 0,
    winner_option_id TEXT,
    options_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 角色投票
CREATE TABLE IF NOT EXISTS character_polls (
    poll_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    week_label TEXT NOT NULL,
    question TEXT NOT NULL,
    description TEXT,
    status TEXT DEFAULT 'active',
    total_votes INTEGER DEFAULT 0,
    closed_at TIMESTAMP,
    candidates_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 发布队列
CREATE TABLE IF NOT EXISTS publishing_queue (
    project_id TEXT PRIMARY KEY,
    scheduled_at TIMESTAMP NOT NULL,
    status TEXT DEFAULT 'pending',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_run_at TIMESTAMP,
    last_chapter_seq INTEGER,
    chapters_today INTEGER DEFAULT 0,
    today_date TEXT
);

-- 检查点
CREATE TABLE IF NOT EXISTS checkpoints (
    chapter_seq INTEGER PRIMARY KEY,
    state_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_choices_status ON plot_choices(status);
CREATE INDEX IF NOT EXISTS idx_choices_chapter ON plot_choices(chapter_seq);
CREATE INDEX IF NOT EXISTS idx_polls_week ON character_polls(week_label);
CREATE INDEX IF NOT EXISTS idx_queue_scheduled ON publishing_queue(scheduled_at) WHERE status = 'pending';

-- 自动更新 updated_at 触发器
CREATE TRIGGER IF NOT EXISTS trg_publishing_queue_updated_at
AFTER UPDATE ON publishing_queue
BEGIN
    UPDATE publishing_queue SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now') WHERE project_id = NEW.project_id;
END;
"""


import os
import threading

# Protects only the in-memory initialized-cache sets, never blocking I/O.
_cache_lock = threading.RLock()
_initialized_platform: set[tuple[str, int, int]] = set()
_initialized_project: set[tuple[str, int, int]] = set()
_INIT_LOCK_TIMEOUT_SECONDS = 30.0

# Per-database-path in-process locks: one project's slow init never blocks another.
_path_init_locks: dict[str, threading.RLock] = {}
_path_init_locks_guard = threading.Lock()

_PLATFORM_TRIGGER_TABLES = {"users", "reading_progress", "subscriptions"}
_PROJECT_TRIGGER_TABLES = {"publishing_queue"}

_PLATFORM_TRIGGER_DDL = [
    """CREATE TRIGGER IF NOT EXISTS trg_users_updated_at
AFTER UPDATE ON users
BEGIN
    UPDATE users SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now') WHERE user_id = NEW.user_id;
END;""",
    """CREATE TRIGGER IF NOT EXISTS trg_reading_progress_updated_at
AFTER UPDATE ON reading_progress
WHEN NEW.last_read_at IS NULL OR NEW.last_read_at = OLD.last_read_at
BEGIN
    UPDATE reading_progress SET last_read_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
    WHERE user_id = NEW.user_id AND project_id = NEW.project_id;
END;""",
    """CREATE TRIGGER IF NOT EXISTS trg_subscriptions_updated_at
AFTER UPDATE ON subscriptions
BEGIN
    UPDATE subscriptions SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
    WHERE user_id = NEW.user_id AND project_id = NEW.project_id;
END;""",
]

_PROJECT_TRIGGER_DDL = """CREATE TRIGGER IF NOT EXISTS trg_publishing_queue_updated_at
AFTER UPDATE ON publishing_queue
BEGIN
    UPDATE publishing_queue SET updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now') WHERE project_id = NEW.project_id;
END;"""


def _db_init_lock_path(db_path: Path | str) -> Path:
    resolved = Path(db_path).resolve()
    return resolved.with_name(f".{resolved.name}.init.lock")


def _db_path_lock(db_path: Path | str) -> threading.RLock:
    key = str(Path(db_path).resolve())
    with _path_init_locks_guard:
        lock = _path_init_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _path_init_locks[key] = lock
        return lock


def _acquire_db_init_lock(db_path: Path | str) -> FileLock:
    """Serialize schema init/migration for one DB path across processes."""
    lock_path = _db_init_lock_path(db_path)
    lock = FileLock(str(lock_path))
    try:
        lock.acquire(timeout=_INIT_LOCK_TIMEOUT_SECONDS)
    except Timeout as exc:
        raise TimeoutError(
            f"Timed out waiting for database initialization lock: {lock_path}"
        ) from exc
    return lock


def _db_key(db_path: Path | str) -> tuple[str, int, int] | None:
    resolved = str(Path(db_path).resolve())
    try:
        st = os.stat(resolved)
    except FileNotFoundError:
        return None
    return (resolved, st.st_dev, st.st_ino)


def clear_init_cache() -> None:
    with _cache_lock:
        _initialized_platform.clear()
        _initialized_project.clear()


def _normalize_utc_timestamp(value: object) -> str | None:
    """Return a UTC ISO-8601 string for naive timestamps, or None to keep as-is."""
    from datetime import datetime, timezone

    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        return None  # already timezone-aware: preserve exactly
    return dt.replace(tzinfo=timezone.utc).isoformat(timespec="milliseconds")


def _collect_naive_updates(conn, table_specs) -> list[tuple]:
    """Collect legacy naive timestamp rows and their normalized UTC values."""
    updates: list[tuple] = []
    for table, pk_cols, ts_col in table_specs:
        select_cols = ", ".join([*pk_cols, ts_col])
        rows = conn.execute(
            f"SELECT {select_cols} FROM {table} WHERE {ts_col} IS NOT NULL"
        ).fetchall()
        for row in rows:
            raw = row[len(pk_cols)]
            normalized = _normalize_utc_timestamp(raw)
            if normalized is None:
                continue
            pk_values = tuple(row[i] for i in range(len(pk_cols)))
            updates.append((table, pk_cols, ts_col, normalized, pk_values))
    return updates


def _apply_naive_updates(conn, updates: list[tuple]) -> None:
    for table, pk_cols, ts_col, normalized, pk_values in updates:
        where = " AND ".join(f"{col} = ?" for col in pk_cols)
        conn.execute(
            f"UPDATE {table} SET {ts_col} = ? WHERE {where}",
            (normalized, *pk_values),
        )


def _normalize_naive_timestamps(conn, table_specs) -> None:
    """Normalize legacy naive timestamp columns to timezone-aware UTC ISO-8601."""
    _apply_naive_updates(conn, _collect_naive_updates(conn, table_specs))


def init_platform_db(db_path: Path | str) -> None:
    with _cache_lock:
        key = _db_key(db_path)
        if key is not None and key in _initialized_platform:
            return
    path_lock = _db_path_lock(db_path)
    with path_lock:
        with _cache_lock:
            key = _db_key(db_path)
            if key is not None and key in _initialized_platform:
                return
        init_lock = _acquire_db_init_lock(db_path)
        try:
            conn = DBManager.get(db_path)
            try:
                conn.executescript(PLATFORM_SCHEMA)
                conn.commit()
                _migrate_users(conn)
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise
            new_key = _db_key(db_path)
            if new_key is not None:
                with _cache_lock:
                    _initialized_platform.add(new_key)
        finally:
            init_lock.release()


def _migrate_users(conn) -> None:
    import secrets
    import sqlite3

    conn.execute("BEGIN IMMEDIATE")
    try:
        try:
            conn.execute("ALTER TABLE users ADD COLUMN api_token TEXT")
        except sqlite3.OperationalError:
            pass
        token_rows = conn.execute(
            "SELECT user_id FROM users WHERE api_token IS NULL OR api_token = ''"
        ).fetchall()
        table_specs = [
            ("users", ("user_id",), "created_at"),
            ("users", ("user_id",), "updated_at"),
            ("reading_progress", ("user_id", "project_id"), "last_read_at"),
            ("plot_votes", ("vote_id",), "voted_at"),
            ("character_votes", ("vote_id",), "voted_at"),
            ("subscriptions", ("user_id", "project_id"), "created_at"),
            ("subscriptions", ("user_id", "project_id"), "updated_at"),
            ("feedbacks", ("feedback_id",), "created_at"),
            ("user_interactions", ("interaction_id",), "created_at"),
        ]
        updates = _collect_naive_updates(conn, table_specs)
        needs_trigger_drop = bool(token_rows) or any(
            update[0] in _PLATFORM_TRIGGER_TABLES for update in updates
        )
        if needs_trigger_drop:
            conn.execute("DROP TRIGGER IF EXISTS trg_users_updated_at")
            conn.execute("DROP TRIGGER IF EXISTS trg_reading_progress_updated_at")
            conn.execute("DROP TRIGGER IF EXISTS trg_subscriptions_updated_at")
        for row in token_rows:
            uid = row["user_id"] if isinstance(row, sqlite3.Row) else row[0]
            conn.execute(
                "UPDATE users SET api_token = ? WHERE user_id = ?",
                (secrets.token_hex(16), uid),
            )
        _apply_naive_updates(conn, updates)
        for ddl in _PLATFORM_TRIGGER_DDL:
            conn.execute(ddl)
        conn.commit()
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise


def init_project_db(db_path: Path | str) -> None:
    with _cache_lock:
        key = _db_key(db_path)
        if key is not None and key in _initialized_project:
            return
    path_lock = _db_path_lock(db_path)
    with path_lock:
        with _cache_lock:
            key = _db_key(db_path)
            if key is not None and key in _initialized_project:
                return
        init_lock = _acquire_db_init_lock(db_path)
        try:
            conn = DBManager.get(db_path)
            try:
                conn.executescript(PROJECT_SCHEMA)
                conn.commit()
                _migrate_publishing_queue(conn)
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise
            new_key = _db_key(db_path)
            if new_key is not None:
                with _cache_lock:
                    _initialized_project.add(new_key)
        finally:
            init_lock.release()


def _migrate_publishing_queue(conn) -> None:
    """Add missing columns and normalize project timestamps (safe on existing DBs)."""
    import sqlite3

    conn.execute("BEGIN IMMEDIATE")
    try:
        migrations = [
            "ALTER TABLE publishing_queue ADD COLUMN last_run_at TIMESTAMP",
            "ALTER TABLE publishing_queue ADD COLUMN last_chapter_seq INTEGER",
            "ALTER TABLE publishing_queue ADD COLUMN chapters_today INTEGER DEFAULT 0",
            "ALTER TABLE publishing_queue ADD COLUMN today_date TEXT",
        ]
        for sql in migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # column already exists
        table_specs = [
            ("plot_choices", ("choice_id",), "created_at"),
            ("plot_choices", ("choice_id",), "deadline"),
            ("character_polls", ("poll_id",), "created_at"),
            ("character_polls", ("poll_id",), "closed_at"),
            ("publishing_queue", ("project_id",), "scheduled_at"),
            ("publishing_queue", ("project_id",), "updated_at"),
            ("publishing_queue", ("project_id",), "last_run_at"),
            ("checkpoints", ("chapter_seq",), "created_at"),
        ]
        updates = _collect_naive_updates(conn, table_specs)
        needs_trigger_drop = any(
            update[0] in _PROJECT_TRIGGER_TABLES for update in updates
        )
        if needs_trigger_drop:
            conn.execute("DROP TRIGGER IF EXISTS trg_publishing_queue_updated_at")
        _apply_naive_updates(conn, updates)
        conn.execute(_PROJECT_TRIGGER_DDL)
        conn.commit()
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
