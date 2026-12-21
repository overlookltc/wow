"""Thin wrapper delegating schema management to Alembic via ``PGPool.ensure_schema``."""
from __future__ import annotations

from pathlib import Path

from ai_novel.db.pg_pool import PGPool


def ensure_schema(
    dsn: str | None = None,
    *,
    revision: str = "head",
    alembic_ini: Path | str | None = None,
) -> None:
    """Apply Alembic migrations to ensure the PostgreSQL schema is up to date."""
    PGPool.ensure_schema(dsn=dsn, revision=revision, alembic_ini=alembic_ini)


__all__ = ["ensure_schema"]
