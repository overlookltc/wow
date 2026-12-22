"""PostgreSQL 16 + pgvector connection pool.

All runtime PostgreSQL access in ``src/ai_novel`` must go through ``PGPool``
rather than calling ``psycopg.connect()`` or ``psycopg_pool.ConnectionPool()``
directly (enforced by ``scripts/check_invariants.py``).
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import psycopg
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)

DEFAULT_POOL_MIN_SIZE = 2
DEFAULT_POOL_MAX_SIZE = 20
# ``advisory_lock`` keeps one connection while the locked work uses another.
MIN_POOL_MAX_SIZE = 2
DEFAULT_VECTOR_DIM = 384

_VECTOR_TYPE_RE = re.compile(r"^vector\((\d+)\)$")
_REPO_ROOT = Path(__file__).resolve().parents[3]


def normalize_pg_url(raw_url: str, *, for_sqlalchemy: bool = False) -> str:
    """Validate and normalize a PostgreSQL connection URL.

    Accepts ``postgres://``, ``postgresql://``, and ``postgresql+psycopg://``.
    Rejects empty strings, non-PostgreSQL schemes, and ``psycopg2`` URLs.
    Returns ``postgresql+psycopg://`` when ``for_sqlalchemy=True``, otherwise
    ``postgresql://`` suitable for ``psycopg`` / ``psycopg_pool``.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("DATABASE_URL must be a non-empty PostgreSQL URL.")
    url = raw_url.strip()
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme == "postgresql+psycopg":
        rest = url[len("postgresql+psycopg://") :]
    elif scheme == "postgresql":
        rest = url[len("postgresql://") :]
    elif scheme == "postgres":
        rest = url[len("postgres://") :]
    elif scheme == "postgresql+psycopg2":
        raise ValueError(
            "psycopg2 URLs are not supported; use postgresql:// or postgresql+psycopg://."
        )
    else:
        raise ValueError(
            f"Unsupported database URL scheme {parsed.scheme!r}; "
            "expected postgres://, postgresql://, or postgresql+psycopg://."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("PostgreSQL URL must include a valid host.")
    prefix = "postgresql+psycopg://" if for_sqlalchemy else "postgresql://"
    return prefix + rest


def parse_database_name(raw_url: str) -> str:
    """Return the database name component of a validated PostgreSQL URL."""
    normalized = normalize_pg_url(raw_url)
    path = urlsplit(normalized).path.lstrip("/")
    return path.split("/", 1)[0]


def parse_pool_size(value: int | str, *, name: str) -> int:
    """Parse and validate a strictly positive finite integer setting."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got bool {value!r}.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not re.fullmatch(r"[+-]?\d+", text):
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        parsed = int(text)
    else:
        raise ValueError(f"{name} must be a positive integer, got {type(value).__name__} {value!r}.")
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0, got {parsed}.")
    return parsed


def validate_pool_bounds(min_size: int | str, max_size: int | str) -> tuple[int, int]:
    """Validate pool min_size / max_size bounds (positive ints, min <= max, max >= 2)."""
    min_val = parse_pool_size(min_size, name="DB_POOL_MIN_SIZE")
    max_val = parse_pool_size(max_size, name="DB_POOL_MAX_SIZE")
    if max_val < MIN_POOL_MAX_SIZE:
        raise ValueError(
            f"DB_POOL_MAX_SIZE must be >= {MIN_POOL_MAX_SIZE}, got {max_val}: "
            "a project lock and the work it protects each need a connection."
        )
    if min_val > max_val:
        raise ValueError(
            f"DB_POOL_MIN_SIZE ({min_val}) must be <= DB_POOL_MAX_SIZE ({max_val})."
        )
    return min_val, max_val


def _register_vector_if_present(conn: psycopg.Connection[Any]) -> None:
    """Register pgvector adapters on ``conn`` if the ``vector`` type exists.

    On a brand-new database before Alembic runs ``CREATE EXTENSION vector``,
    calling ``register_vector`` unconditionally raises ``ProgrammingError`` and
    prevents the pool from opening connections. Check ``pg_type`` first and
    leave the connection in IDLE transaction state as required by
    ``psycopg_pool``.
    """
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_type WHERE typname = 'vector' LIMIT 1")
            has_vector = cur.fetchone() is not None
        if has_vector:
            register_vector(conn)
        else:
            logger.warning(
                "pgvector extension is not installed yet; skipping register_vector until migrations run."
            )
    except Exception:
        if not conn.autocommit:
            conn.rollback()
        raise
    else:
        if not conn.autocommit:
            conn.commit()


class PGPool:
    """Process-wide PostgreSQL connection pool built on ``psycopg_pool.ConnectionPool``."""

    _lock = threading.RLock()
    _pool: ConnectionPool | None = None
    _dsn: str | None = None
    _min_size: int = DEFAULT_POOL_MIN_SIZE
    _max_size: int = DEFAULT_POOL_MAX_SIZE
    _pool_kwargs: dict[str, Any] = {}

    @classmethod
    def _configure_connection(cls, conn: psycopg.Connection[Any]) -> None:
        conn.row_factory = dict_row
        _register_vector_if_present(conn)

    @classmethod
    def _build_pool(
        cls,
        dsn: str,
        min_size: int,
        max_size: int,
        *,
        open_pool: bool,
        pool_kwargs: dict[str, Any],
    ) -> ConnectionPool:
        kwargs = dict(pool_kwargs)
        conn_kwargs = dict(kwargs.pop("kwargs", None) or {})
        conn_kwargs.setdefault("row_factory", dict_row)
        return ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=open_pool,
            kwargs=conn_kwargs,
            configure=cls._configure_connection,
            **kwargs,
        )

    @classmethod
    def configure(
        cls,
        dsn: str | None = None,
        *,
        min_size: int | str | None = None,
        max_size: int | str | None = None,
        open_pool: bool = True,
        **pool_kwargs: Any,
    ) -> ConnectionPool:
        """Configure (or reconfigure) the global connection pool.

        Closes any previously active pool before replacing it.
        """
        raw_dsn = dsn if dsn is not None else os.environ.get("DATABASE_URL", "")
        normalized_dsn = normalize_pg_url(raw_dsn)
        raw_min = min_size if min_size is not None else os.environ.get("DB_POOL_MIN_SIZE", DEFAULT_POOL_MIN_SIZE)
        raw_max = max_size if max_size is not None else os.environ.get("DB_POOL_MAX_SIZE", DEFAULT_POOL_MAX_SIZE)
        min_val, max_val = validate_pool_bounds(raw_min, raw_max)

        with cls._lock:
            old_pool = cls._pool
            cls._pool = None
            if old_pool is not None:
                old_pool.close()
            pool = cls._build_pool(
                normalized_dsn,
                min_val,
                max_val,
                open_pool=open_pool,
                pool_kwargs=pool_kwargs,
            )
            cls._pool = pool
            cls._dsn = normalized_dsn
            cls._min_size = min_val
            cls._max_size = max_val
            cls._pool_kwargs = dict(pool_kwargs)
            return pool

    @classmethod
    def _get_pool(cls) -> ConnectionPool:
        with cls._lock:
            if cls._pool is None:
                return cls.configure()
            return cls._pool

    @staticmethod
    def _checkout(pool: ConnectionPool) -> psycopg.Connection[Any]:
        """Take a live connection, discarding any the server dropped (restart, failover).

        ``ConnectionPool(check=...)`` is not used because it backs off 1s, 2s, 4s, ...
        after each dead connection, so a handful of them exhausts the pool timeout.
        """
        deadline = time.monotonic() + pool.timeout
        while True:
            conn = pool.getconn(timeout=max(deadline - time.monotonic(), 0.0))
            try:
                ConnectionPool.check_connection(conn)
            except psycopg.Error:
                pool.putconn(conn)  # broken: the pool drops it and opens a replacement
            except BaseException:
                pool.putconn(conn)
                raise
            else:
                return conn

    @classmethod
    @contextmanager
    def connection(cls) -> Iterator[psycopg.Connection[Any]]:
        """Yield a pooled connection configured with ``dict_row`` and pgvector."""
        pool = cls._get_pool()
        conn = cls._checkout(pool)
        try:
            with conn:  # commit or roll back, as ``ConnectionPool.connection()`` does
                yield conn
        finally:
            pool.putconn(conn)

    @classmethod
    @contextmanager
    def transaction(cls) -> Iterator[psycopg.Connection[Any]]:
        """Yield a pooled connection inside an ACID transaction block."""
        with cls.connection() as conn:
            with conn.transaction():
                yield conn

    @classmethod
    @contextmanager
    def advisory_lock(cls, lock_key: str) -> Iterator[bool]:
        """Acquire a session-level PostgreSQL advisory lock on an idle pooled connection.

        Yields ``True`` if the lock was acquired, ``False`` if another session
        currently holds it. The connection stays outside any transaction block
        while yielded so slow operations (such as LLM calls) never hold an
        open ``idle in transaction`` snapshot. If unlocking fails or the
        connection breaks, the connection is closed and discarded rather than
        being returned to the pool with a held lock.
        """
        if not isinstance(lock_key, str) or not lock_key.strip():
            raise ValueError(f"lock_key must be a non-empty string, got {lock_key!r}.")
        pool = cls._get_pool()
        conn = cls._checkout(pool)
        orig_autocommit = conn.autocommit
        acquired = False
        poisoned = False
        try:
            if not conn.autocommit:
                conn.rollback()
                conn.autocommit = True
            row = conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
                (lock_key,),
            ).fetchone()
            acquired = bool(row["acquired"] if isinstance(row, dict) else row[0])
            yield acquired
        finally:
            if acquired:
                try:
                    if conn.closed or conn.broken:
                        poisoned = True
                    else:
                        if not conn.autocommit:
                            conn.rollback()
                            conn.autocommit = True
                        unlock_row = conn.execute(
                            "SELECT pg_advisory_unlock(hashtextextended(%s, 0)) AS unlocked",
                            (lock_key,),
                        ).fetchone()
                        unlocked = bool(
                            unlock_row["unlocked"]
                            if isinstance(unlock_row, dict)
                            else unlock_row[0]
                        )
                        if not unlocked:
                            logger.warning(
                                "pg_advisory_unlock returned false for lock_key=%r; discarding connection.",
                                lock_key,
                            )
                            poisoned = True
                except Exception:
                    logger.warning(
                        "Failed to release advisory lock for lock_key=%r; discarding connection.",
                        lock_key,
                        exc_info=True,
                    )
                    poisoned = True
            if not poisoned:
                try:
                    if not conn.closed and not conn.broken and conn.autocommit != orig_autocommit:
                        conn.autocommit = orig_autocommit
                except Exception:
                    logger.warning(
                        "Failed to restore autocommit on advisory lock connection; discarding.",
                        exc_info=True,
                    )
                    poisoned = True
            if poisoned:
                try:
                    conn.close()
                except Exception:
                    logger.warning(
                        "Error closing poisoned advisory lock connection.",
                        exc_info=True,
                    )
            try:
                pool.putconn(conn)
            except Exception:
                logger.warning(
                    "Error returning advisory lock connection to pool.",
                    exc_info=True,
                )

    @classmethod
    def close(cls) -> None:
        """Close the active connection pool (idempotent)."""
        with cls._lock:
            pool = cls._pool
            cls._pool = None
            cls._dsn = None
            cls._pool_kwargs = {}
        if pool is not None:
            pool.close()

    @classmethod
    def is_configured(cls) -> bool:
        """Return whether a pool instance is currently configured."""
        with cls._lock:
            return cls._pool is not None

    @classmethod
    def ensure_schema(
        cls,
        dsn: str | None = None,
        *,
        revision: str = "head",
        alembic_ini: Path | str | None = None,
    ) -> None:
        """Apply Alembic migrations without duplicating DDL in application code.

        If an active pool targets the same database, recycle it afterwards so
        connections pick up newly installed extensions (such as ``vector``).
        """
        with cls._lock:
            active_dsn = cls._dsn
            active_min = cls._min_size
            active_max = cls._max_size
            active_kwargs = dict(cls._pool_kwargs)

        raw_dsn = dsn if dsn is not None else (active_dsn or os.environ.get("DATABASE_URL", ""))
        normalized_pg_dsn = normalize_pg_url(raw_dsn)
        sqla_url = normalize_pg_url(raw_dsn, for_sqlalchemy=True)

        ini_path = Path(alembic_ini) if alembic_ini is not None else (_REPO_ROOT / "alembic.ini")
        if not ini_path.is_file():
            raise FileNotFoundError(f"Alembic config not found at {ini_path}")

        cfg = AlembicConfig(str(ini_path))
        cfg.attributes["database_url"] = sqla_url
        cfg.attributes["configure_logger"] = False
        alembic_command.upgrade(cfg, revision)

        with cls._lock:
            if cls._pool is not None and cls._dsn == normalized_pg_dsn:
                old_pool = cls._pool
                cls._pool = None
                old_pool.close()
                cls._pool = cls._build_pool(
                    active_dsn or normalized_pg_dsn,
                    active_min,
                    active_max,
                    open_pool=True,
                    pool_kwargs=active_kwargs,
                )

    @classmethod
    def verify_vector_dimension(
        cls,
        expected_dim: int = DEFAULT_VECTOR_DIM,
        *,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        """Verify that ``l3_chunks.embedding`` matches ``vector(expected_dim)``."""
        expected = parse_pool_size(expected_dim, name="expected_dim")
        query = """
            SELECT format_type(a.atttypid, a.atttypmod) AS col_type
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = current_schema()
              AND c.relname = 'l3_chunks'
              AND a.attname = 'embedding'
              AND a.attnum > 0
              AND NOT a.attisdropped
        """
        if conn is not None:
            row = conn.execute(query).fetchone()
        else:
            with cls.connection() as pooled_conn:
                row = pooled_conn.execute(query).fetchone()

        if row is None:
            raise ValueError("Column l3_chunks.embedding not found in current schema.")

        col_type = row["col_type"] if isinstance(row, dict) else row[0]
        match = _VECTOR_TYPE_RE.fullmatch(str(col_type))
        if not match:
            raise ValueError(
                f"Column l3_chunks.embedding has unexpected type {col_type!r}; "
                f"expected vector({expected})."
            )
        actual = int(match.group(1))
        if actual != expected:
            raise ValueError(
                f"l3_chunks.embedding dimension mismatch: database has vector({actual}), "
                f"expected vector({expected}). Run `alembic upgrade head`; if that changes nothing, "
                "the embedding model has the wrong size."
            )
        return actual
