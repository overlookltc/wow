"""PostgreSQL-backed atomic checkpoint manager using ``checkpoints`` and ``l2_documents``."""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from ai_novel.db.pg_pool import PGPool
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument
from ai_novel.utils import validate_path_segment


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _validate_chapter_seq(chapter_seq: int) -> int:
    if isinstance(chapter_seq, bool) or not isinstance(chapter_seq, int) or chapter_seq <= 0:
        raise ValueError(f"chapter_seq must be a positive integer, got {chapter_seq!r}")
    return chapter_seq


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


class CheckpointManager:
    """Snapshots and atomically restores L2 state in PostgreSQL ``checkpoints``."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._l2 = L2Store(self.project_id)

    def save(
        self,
        chapter_seq: int,
        state: dict[str, Any] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        seq = _validate_chapter_seq(chapter_seq)
        state_payload = {} if state is None else state
        if not isinstance(state_payload, dict):
            raise ValueError(f"state must be a dict or None, got {type(state_payload).__name__}")
        now = datetime.now(timezone.utc)

        with _write_conn(conn) as c:
            docs = self._l2.read_all(conn=c)
            snapshot = {name: doc.model_dump(mode="json") for name, doc in docs.items()}
            c.execute(
                """
                INSERT INTO checkpoints (project_id, chapter_seq, state, l2_snapshot, created_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (project_id, chapter_seq) DO UPDATE SET
                    state = EXCLUDED.state,
                    l2_snapshot = EXCLUDED.l2_snapshot,
                    created_at = EXCLUDED.created_at
                """,
                (
                    self.project_id,
                    seq,
                    Jsonb(state_payload, dumps=_strict_json_dumps),
                    Jsonb(snapshot, dumps=_strict_json_dumps),
                    now,
                ),
            )
        return seq

    def get(
        self,
        chapter_seq: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        seq = _validate_chapter_seq(chapter_seq)
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT chapter_seq, state, l2_snapshot, created_at
                FROM checkpoints
                WHERE project_id = %s AND chapter_seq = %s
                """,
                (self.project_id, seq),
            ).fetchone()
        if row is None:
            return None
        return {
            "chapter_seq": row["chapter_seq"],
            "state": dict(row["state"] or {}),
            "l2_snapshot": dict(row["l2_snapshot"] or {}),
            "created_at": row["created_at"],
        }

    def list_checkpoints(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[int]:
        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT chapter_seq
                FROM checkpoints
                WHERE project_id = %s
                ORDER BY chapter_seq ASC
                """,
                (self.project_id,),
            ).fetchall()
        return [int(row["chapter_seq"]) for row in rows]

    def restore(
        self,
        chapter_seq: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        seq = _validate_chapter_seq(chapter_seq)
        with _write_conn(conn) as c:
            row = c.execute(
                """
                SELECT state, l2_snapshot
                FROM checkpoints
                WHERE project_id = %s AND chapter_seq = %s
                """,
                (self.project_id, seq),
            ).fetchone()
            if row is None:
                raise FileNotFoundError(
                    f"Checkpoint not found for project '{self.project_id}', chapter {seq}"
                )

            raw_snapshot = row["l2_snapshot"]
            if not isinstance(raw_snapshot, dict):
                raise ValueError(
                    f"Invalid l2_snapshot for project '{self.project_id}', chapter {seq}: "
                    f"expected dict, got {type(raw_snapshot).__name__}"
                )

            docs_to_restore: list[AMSDocument] = []
            for module_name, raw_doc in raw_snapshot.items():
                if not isinstance(raw_doc, dict):
                    raise ValueError(
                        f"Invalid AMS document for module '{module_name}' in checkpoint {seq}"
                    )
                try:
                    docs_to_restore.append(AMSDocument.model_validate(raw_doc))
                except ValidationError as exc:
                    raise ValueError(
                        f"Invalid AMS document for module '{module_name}' in checkpoint {seq}: {exc}"
                    ) from exc

            self._l2.clear(conn=c)
            for doc in docs_to_restore:
                self._l2.write(doc, conn=c)

            return dict(row["state"] or {})
