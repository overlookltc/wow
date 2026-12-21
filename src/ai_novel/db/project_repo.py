"""PostgreSQL repository for the ``projects`` root table."""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.models import ProjectManifest
from ai_novel.utils import validate_path_segment

_VALID_STATUSES = frozenset({"init", "serializing", "suspended", "completed"})
_UNSET: Any = object()

# Transaction-level advisory lock key prefix: votes share it, a project delete owns it.
PROJECT_DELETE_LOCK_PREFIX = "project-delete:"

_SELECT_COLUMNS = """
    project_id, status, title, genre, synopsis, tags, season, update_schedule,
    schedule, progress, quality_gate, created_at, confirmed_at
"""


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _jsonb(value: dict[str, Any]) -> Jsonb:
    if not isinstance(value, dict):
        raise ValueError(f"Expected dict for JSONB column, got {type(value).__name__}.")
    return Jsonb(value, dumps=_strict_json_dumps)


def _to_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_status(status: str) -> str:
    if status not in _VALID_STATUSES:
        raise ValueError(
            f"Invalid project status {status!r}; expected one of {sorted(_VALID_STATUSES)}."
        )
    return status


def _row_to_manifest(row: dict[str, Any]) -> ProjectManifest:
    return ProjectManifest(
        project_id=row["project_id"],
        status=row["status"],
        title=row["title"],
        genre=row["genre"],
        synopsis=row["synopsis"] or "",
        tags=list(row["tags"] or []),
        season=row["season"] or "Season 1",
        update_schedule=row["update_schedule"] or "New chapters weekly",
        created_at=_to_utc(row["created_at"]) or datetime.now(timezone.utc),
        confirmed_at=_to_utc(row["confirmed_at"]),
        schedule=dict(row["schedule"] or {}),
        progress=dict(row["progress"] or {}),
        quality_gate=dict(row["quality_gate"] or {}),
    )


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


class ProjectRepository:
    """Stateless PostgreSQL repository for ``projects`` metadata."""

    def create(
        self,
        manifest: ProjectManifest,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest:
        if not isinstance(manifest, ProjectManifest):
            raise TypeError(f"expected ProjectManifest, got {type(manifest).__name__}")
        project_id = validate_path_segment(manifest.project_id, field_name="project_id")
        status = _validate_status(manifest.status)
        created_at = _to_utc(manifest.created_at) or datetime.now(timezone.utc)
        confirmed_at = _to_utc(manifest.confirmed_at)
        tags = list(manifest.tags or [])

        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                INSERT INTO projects (
                    project_id, status, title, genre, synopsis, tags, season,
                    update_schedule, schedule, progress, quality_gate,
                    created_at, confirmed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_SELECT_COLUMNS}
                """,
                (
                    project_id,
                    status,
                    manifest.title,
                    manifest.genre,
                    manifest.synopsis,
                    tags,
                    manifest.season,
                    manifest.update_schedule,
                    _jsonb(manifest.schedule),
                    _jsonb(manifest.progress),
                    _jsonb(manifest.quality_gate),
                    created_at,
                    confirmed_at,
                ),
            ).fetchone()
        return _row_to_manifest(row)

    def upsert(
        self,
        manifest: ProjectManifest,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest:
        if not isinstance(manifest, ProjectManifest):
            raise TypeError(f"expected ProjectManifest, got {type(manifest).__name__}")
        project_id = validate_path_segment(manifest.project_id, field_name="project_id")
        status = _validate_status(manifest.status)
        created_at = _to_utc(manifest.created_at) or datetime.now(timezone.utc)
        confirmed_at = _to_utc(manifest.confirmed_at)
        tags = list(manifest.tags or [])

        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                INSERT INTO projects (
                    project_id, status, title, genre, synopsis, tags, season,
                    update_schedule, schedule, progress, quality_gate,
                    created_at, confirmed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (project_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    title = EXCLUDED.title,
                    genre = EXCLUDED.genre,
                    synopsis = EXCLUDED.synopsis,
                    tags = EXCLUDED.tags,
                    season = EXCLUDED.season,
                    update_schedule = EXCLUDED.update_schedule,
                    schedule = EXCLUDED.schedule,
                    progress = EXCLUDED.progress,
                    quality_gate = EXCLUDED.quality_gate,
                    confirmed_at = EXCLUDED.confirmed_at
                RETURNING {_SELECT_COLUMNS}
                """,
                (
                    project_id,
                    status,
                    manifest.title,
                    manifest.genre,
                    manifest.synopsis,
                    tags,
                    manifest.season,
                    manifest.update_schedule,
                    _jsonb(manifest.schedule),
                    _jsonb(manifest.progress),
                    _jsonb(manifest.quality_gate),
                    created_at,
                    confirmed_at,
                ),
            ).fetchone()
        return _row_to_manifest(row)

    def get(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                f"SELECT {_SELECT_COLUMNS} FROM projects WHERE project_id = %s",
                (safe_id,),
            ).fetchone()
        if row is None:
            return None
        return _row_to_manifest(row)

    def list_all(
        self,
        *,
        status: str | None = None,
        statuses: list[str] | tuple[str, ...] | set[str] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[ProjectManifest]:
        params: list[Any] = []
        where_clause = ""
        if status is not None and statuses is not None:
            raise ValueError("Pass either status or statuses, not both.")
        if status is not None:
            _validate_status(status)
            where_clause = "WHERE status = %s"
            params.append(status)
        elif statuses is not None:
            status_list = [_validate_status(s) for s in statuses]
            if not status_list:
                return []
            where_clause = "WHERE status = ANY(%s)"
            params.append(status_list)

        with _read_conn(conn) as c:
            rows = c.execute(
                f"SELECT {_SELECT_COLUMNS} FROM projects {where_clause} ORDER BY created_at ASC, project_id ASC",
                params,
            ).fetchall()
        return [_row_to_manifest(r) for r in rows]

    def update_status(
        self,
        project_id: str,
        status: str,
        *,
        confirmed_at: datetime | None = _UNSET,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        valid_status = _validate_status(status)
        with _write_conn(conn) as c:
            if confirmed_at is _UNSET:
                row = c.execute(
                    f"""
                    UPDATE projects
                    SET status = %s
                    WHERE project_id = %s
                    RETURNING {_SELECT_COLUMNS}
                    """,
                    (valid_status, safe_id),
                ).fetchone()
            else:
                row = c.execute(
                    f"""
                    UPDATE projects
                    SET status = %s, confirmed_at = %s
                    WHERE project_id = %s
                    RETURNING {_SELECT_COLUMNS}
                    """,
                    (valid_status, _to_utc(confirmed_at), safe_id),
                ).fetchone()
        return _row_to_manifest(row) if row is not None else None

    def update_progress(
        self,
        project_id: str,
        progress: dict[str, Any],
        *,
        merge: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        payload = _jsonb(progress)
        expr = "COALESCE(progress, '{}'::jsonb) || %s::jsonb" if merge else "%s::jsonb"
        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                UPDATE projects
                SET progress = {expr}
                WHERE project_id = %s
                RETURNING {_SELECT_COLUMNS}
                """,
                (payload, safe_id),
            ).fetchone()
        return _row_to_manifest(row) if row is not None else None

    def update_schedule(
        self,
        project_id: str,
        schedule: dict[str, Any],
        *,
        update_schedule: str | None = None,
        merge: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        payload = _jsonb(schedule)
        expr = "COALESCE(schedule, '{}'::jsonb) || %s::jsonb" if merge else "%s::jsonb"
        with _write_conn(conn) as c:
            if update_schedule is None:
                row = c.execute(
                    f"""
                    UPDATE projects
                    SET schedule = {expr}
                    WHERE project_id = %s
                    RETURNING {_SELECT_COLUMNS}
                    """,
                    (payload, safe_id),
                ).fetchone()
            else:
                row = c.execute(
                    f"""
                    UPDATE projects
                    SET schedule = {expr}, update_schedule = %s
                    WHERE project_id = %s
                    RETURNING {_SELECT_COLUMNS}
                    """,
                    (payload, update_schedule, safe_id),
                ).fetchone()
        return _row_to_manifest(row) if row is not None else None

    def update_title(
        self,
        project_id: str,
        title: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        if not isinstance(title, str):
            raise ValueError(f"title must be a string, got {type(title).__name__}.")
        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                UPDATE projects
                SET title = %s
                WHERE project_id = %s
                RETURNING {_SELECT_COLUMNS}
                """,
                (title, safe_id),
            ).fetchone()
        return _row_to_manifest(row) if row is not None else None

    def delete(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            # Wait for votes in progress and hold back new ones (see InteractRepository).
            c.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (PROJECT_DELETE_LOCK_PREFIX + safe_id,),
            )
            row = c.execute(
                "DELETE FROM projects WHERE project_id = %s RETURNING project_id",
                (safe_id,),
            ).fetchone()
            if row is not None:
                c.execute(
                    "DELETE FROM user_interactions WHERE data->>'project_id' = %s",
                    (safe_id,),
                )
        return row is not None
