"""Alembic migration environment for PostgreSQL 16 + pgvector."""
from __future__ import annotations

import os
from logging.config import fileConfig
from urllib.parse import urlsplit

from alembic import context
from sqlalchemy import create_engine, pool

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = None


def _normalize_sqlalchemy_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to SQLAlchemy psycopg (v3) dialect."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("DATABASE_URL is required and must be a non-empty PostgreSQL URL.")
    url = raw_url.strip()
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme == "postgresql+psycopg":
        normalized = url
    elif scheme == "postgresql":
        normalized = "postgresql+psycopg://" + url[len("postgresql://") :]
    elif scheme == "postgres":
        normalized = "postgresql+psycopg://" + url[len("postgres://") :]
    elif scheme == "postgresql+psycopg2":
        raise ValueError(
            "psycopg2 URLs are not supported; use postgresql:// or postgresql+psycopg://."
        )
    else:
        raise ValueError(
            f"Unsupported database URL scheme {parsed.scheme!r}; "
            "expected postgres://, postgresql://, or postgresql+psycopg://."
        )
    if not parsed.netloc:
        raise ValueError("PostgreSQL URL must include a host (netloc).")
    return normalized


def _resolve_database_url() -> str:
    override = (
        config.attributes.get("database_url")
        or config.attributes.get("sqlalchemy_url")
        or config.get_main_option("sqlalchemy.url")
        or os.environ.get("DATABASE_URL")
        or ""
    )
    return _normalize_sqlalchemy_url(override)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _resolve_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = config.attributes.get("connection")
    if connectable is not None:
        context.configure(connection=connectable, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
        return

    url = _resolve_database_url()
    engine = create_engine(url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
