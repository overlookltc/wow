"""PostgreSQL-backed keyword RAG index operating on ``l3_chunks``."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.utils import validate_path_segment


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _normalize_tokens(text: str) -> list[str]:
    """Lowercase. Keep alphanumeric tokens of length >= 2 and CJK runs of any length."""
    return re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]+", text.lower())


def _score_text(query_tokens: list[str], text: str) -> int:
    """Return count of unique query tokens present in text."""
    text_lower = text.lower()
    return sum(1 for t in query_tokens if t in text_lower)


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


class L3Index:
    """Lightweight keyword RAG index persisted in PostgreSQL ``l3_chunks``."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")

    def add_document(
        self,
        partition: str,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        *,
        chapter_seq: int | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_partition = validate_path_segment(partition, field_name="partition")
        safe_doc_id = validate_path_segment(doc_id, field_name="doc_id")
        meta = dict(metadata) if isinstance(metadata, dict) else {}
        if chapter_seq is not None and (
            isinstance(chapter_seq, bool) or not isinstance(chapter_seq, int) or chapter_seq <= 0
        ):
            raise ValueError(f"chapter_seq must be a positive integer, got {chapter_seq!r}")

        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO l3_chunks (
                    project_id, partition, doc_id, chapter_seq, content, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (project_id, partition, doc_id)
                    WHERE doc_id IS NOT NULL
                DO UPDATE SET
                    chapter_seq = COALESCE(EXCLUDED.chapter_seq, l3_chunks.chapter_seq),
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata
                """,
                (
                    self.project_id,
                    safe_partition,
                    safe_doc_id,
                    chapter_seq,
                    str(text),
                    Jsonb(meta, dumps=_strict_json_dumps),
                ),
            )

    def search(
        self,
        partition: str,
        query: str,
        top_k: int = 3,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            return []
        safe_partition = validate_path_segment(partition, field_name="partition")
        query_tokens = _normalize_tokens(query)
        if not query_tokens:
            return []

        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT id, partition, doc_id, content, metadata
                FROM l3_chunks
                WHERE project_id = %s AND partition = %s
                ORDER BY id ASC
                """,
                (self.project_id, safe_partition),
            ).fetchall()

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for row in rows:
            content = str(row["content"])
            score = _score_text(query_tokens, content)
            if score > 0:
                doc = {
                    "partition": row["partition"],
                    "doc_id": row["doc_id"],
                    "text": content,
                    "metadata": dict(row["metadata"] or {}) if isinstance(row["metadata"], dict) else {},
                }
                scored.append((score, int(row["id"]), doc))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [doc for _, _, doc in scored[:top_k]]
