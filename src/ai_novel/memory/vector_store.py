"""PostgreSQL + pgvector-backed vector store for L3 semantic retrieval (``l3_chunks``)."""
from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.memory.embedding import create_encoder, encoder_dimension, query_text
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

_UNSET: Any = object()
_CORE_KEYS = frozenset({"id", "partition", "doc_id", "chapter_seq", "text", "content", "metadata", "score"})


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _jsonb_dict(value: dict[str, Any]) -> Jsonb:
    if not isinstance(value, dict):
        raise ValueError(f"Expected dict for JSONB metadata, got {type(value).__name__}.")
    return Jsonb(value, dumps=_strict_json_dumps)


def _extract_chapter_seq(raw_seq: Any = None, raw_chapter_id: Any = None) -> int | None:
    if raw_seq is not None:
        if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq <= 0:
            raise ValueError(f"chapter_seq must be a positive integer, got {raw_seq!r}")
        return raw_seq
    if isinstance(raw_chapter_id, str):
        match = re.search(r"(\d+)\s*$", raw_chapter_id.strip())
        if match is not None:
            seq = int(match.group(1))
            if seq > 0:
                return seq
    return None


def _validate_vector_matrix(vectors: Any, expected_dim: int) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, axis=0)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        actual = arr.shape[1] if arr.ndim == 2 else arr.shape
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {actual}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vectors contain non-finite values (NaN/Inf).")
    return arr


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


def _build_filter_clauses(
    filter_dict: dict[str, Any] | None,
    *,
    default_partition: str | None,
) -> tuple[list[str], list[Any], bool]:
    """Return SQL WHERE fragments, bound parameters, and impossible-match flag."""
    clauses: list[str] = []
    params: list[Any] = []
    has_explicit_partition = False

    if filter_dict:
        scalar_meta: dict[str, Any] = {}
        for key, expected in filter_dict.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Invalid filter key: {key!r}")
            if key == "partition":
                has_explicit_partition = True
                if isinstance(expected, list):
                    if not expected:
                        return clauses, params, True
                    clauses.append("partition = ANY(%s::text[])")
                    params.append([str(item) for item in expected])
                else:
                    clauses.append("partition = %s")
                    params.append(str(expected))
                continue
            if key == "chapter_seq" and not isinstance(expected, list):
                if isinstance(expected, bool) or not isinstance(expected, int):
                    return clauses, params, True
                clauses.append("chapter_seq = %s")
                params.append(expected)
                continue
            if key == "doc_id" and not isinstance(expected, list):
                clauses.append("doc_id = %s")
                params.append(str(expected))
                continue

            if isinstance(expected, list):
                if not expected:
                    return clauses, params, True
                clauses.append(
                    """
                    EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements(
                            CASE
                                WHEN jsonb_typeof(metadata -> %s) = 'array' THEN metadata -> %s
                                WHEN metadata ? %s THEN jsonb_build_array(metadata -> %s)
                                ELSE '[]'::jsonb
                            END
                        ) AS elem
                        WHERE elem = ANY(%s::jsonb[])
                    )
                    """
                )
                params.extend([key, key, key, key, [_strict_json_dumps(item) for item in expected]])
            else:
                scalar_meta[key] = expected

        if scalar_meta:
            clauses.append("metadata @> %s::jsonb")
            params.append(_strict_json_dumps(scalar_meta))

    if not has_explicit_partition and default_partition is not None:
        clauses.append("partition = %s")
        params.append(default_partition)

    return clauses, params, False


class VectorStore:
    """Stateless PostgreSQL + pgvector store operating on ``l3_chunks``."""

    def __init__(self, project_id: str, partition: str = "prose") -> None:
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self.partition = validate_path_segment(partition, field_name="partition")

    def _verify_dimension(self, conn: psycopg.Connection[Any] | None = None) -> int:
        dim = encoder_dimension()
        return PGPool.verify_vector_dimension(dim, conn=conn)

    def _resolve_partition(self, partition: Any) -> str | None:
        if partition is _UNSET:
            return self.partition
        if partition is None:
            return None
        return validate_path_segment(partition, field_name="partition")

    def add(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        partition: str | None = None,
        doc_ids: list[str | None] | None = None,
        chapter_seqs: list[int | None] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[int]:
        if not texts:
            return []

        dim = self._verify_dimension(conn=conn)
        encoder = create_encoder()
        vectors = _validate_vector_matrix(encoder.encode(texts), dim)
        if vectors.shape[0] != len(texts):
            raise ValueError(
                f"Encoder returned {vectors.shape[0]} vectors for {len(texts)} texts."
            )

        ids: list[int] = []
        with _write_conn(conn) as c:
            for i, text in enumerate(texts):
                raw_meta = metadatas[i] if metadatas and i < len(metadatas) else {}
                meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}

                raw_partition = (
                    partition
                    if partition is not None
                    else (meta.get("partition") or self.partition)
                )
                row_partition = validate_path_segment(str(raw_partition), field_name="partition")

                raw_doc_id = (
                    doc_ids[i]
                    if doc_ids is not None and i < len(doc_ids)
                    else meta.get("doc_id")
                )
                row_doc_id = (
                    validate_path_segment(str(raw_doc_id), field_name="doc_id")
                    if raw_doc_id is not None and str(raw_doc_id) != ""
                    else None
                )

                explicit_seq = (
                    chapter_seqs[i]
                    if chapter_seqs is not None and i < len(chapter_seqs)
                    else meta.get("chapter_seq")
                )
                row_chapter_seq = _extract_chapter_seq(explicit_seq, meta.get("chapter_id"))

                meta_jsonb = _jsonb_dict(meta)
                vec = vectors[i]

                if row_doc_id is not None:
                    row = c.execute(
                        """
                        INSERT INTO l3_chunks (
                            project_id, partition, doc_id, chapter_seq,
                            content, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (project_id, partition, doc_id)
                            WHERE doc_id IS NOT NULL
                        DO UPDATE SET
                            chapter_seq = EXCLUDED.chapter_seq,
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding
                        RETURNING id
                        """,
                        (
                            self.project_id,
                            row_partition,
                            row_doc_id,
                            row_chapter_seq,
                            str(text),
                            meta_jsonb,
                            vec,
                        ),
                    ).fetchone()
                else:
                    row = c.execute(
                        """
                        INSERT INTO l3_chunks (
                            project_id, partition, doc_id, chapter_seq,
                            content, metadata, embedding
                        )
                        VALUES (%s, %s, NULL, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (
                            self.project_id,
                            row_partition,
                            row_chapter_seq,
                            str(text),
                            meta_jsonb,
                            vec,
                        ),
                    ).fetchone()
                ids.append(int(row["id"]))
        return ids

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
        *,
        partition: str | None = _UNSET,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError(f"top_k must be an integer, got {top_k!r}")
        if top_k <= 0:
            return []

        default_partition = self._resolve_partition(partition)
        extra_clauses, extra_params, impossible = _build_filter_clauses(
            filter_dict,
            default_partition=default_partition,
        )
        if impossible:
            return []

        dim = self._verify_dimension(conn=conn)
        encoder = create_encoder()
        query_vec = _validate_vector_matrix(encoder.encode([query_text(query)]), dim)[0]

        where_clauses = ["project_id = %s", "embedding IS NOT NULL", *extra_clauses]
        where_sql = " AND ".join(where_clauses)
        sql = f"""
            SELECT id, partition, doc_id, chapter_seq, content, metadata,
                   -(embedding <#> %s::vector) AS score
            FROM l3_chunks
            WHERE {where_sql}
            ORDER BY embedding <#> %s::vector
            LIMIT %s
        """
        params: list[Any] = [query_vec, self.project_id, *extra_params, query_vec, top_k]

        with _read_conn(conn) as c:
            rows = c.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            meta = dict(row["metadata"] or {}) if isinstance(row["metadata"], dict) else {}
            doc: dict[str, Any] = {}
            for k, v in meta.items():
                if k not in _CORE_KEYS:
                    doc[k] = v
            doc.update(
                {
                    "id": int(row["id"]),
                    "partition": row["partition"],
                    "doc_id": row["doc_id"],
                    "chapter_seq": row["chapter_seq"],
                    "text": row["content"],
                    "content": row["content"],
                    "metadata": meta,
                    "score": float(row["score"]),
                }
            )
            results.append(doc)
        return results

    def delete_by_ids(
        self,
        ids: list[int],
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        if not ids:
            return 0
        valid_ids = [int(i) for i in ids if not isinstance(i, bool)]
        if not valid_ids:
            return 0
        with _write_conn(conn) as c:
            cur = c.execute(
                """
                DELETE FROM l3_chunks
                WHERE project_id = %s AND id = ANY(%s::bigint[])
                """,
                (self.project_id, valid_ids),
            )
            return int(cur.rowcount or 0)

    def delete_where(
        self,
        key: str,
        value: Any,
        *,
        partition: str | None = _UNSET,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid delete_where key: {key!r}")
        clauses = ["project_id = %s"]
        params: list[Any] = [self.project_id]

        target_partition = self._resolve_partition(partition)
        if key != "partition" and target_partition is not None:
            clauses.append("partition = %s")
            params.append(target_partition)

        if key == "chapter_seq" and isinstance(value, int) and not isinstance(value, bool):
            clauses.append("chapter_seq = %s")
            params.append(value)
        elif key == "partition" and isinstance(value, str):
            clauses.append("partition = %s")
            params.append(value)
        elif key == "doc_id" and isinstance(value, str):
            clauses.append("doc_id = %s")
            params.append(value)
        else:
            clauses.append("metadata @> %s::jsonb")
            params.append(_strict_json_dumps({key: value}))

        sql = f"DELETE FROM l3_chunks WHERE {' AND '.join(clauses)}"
        with _write_conn(conn) as c:
            cur = c.execute(sql, params)
            return int(cur.rowcount or 0)

    def delete_chapter(
        self,
        chapter_seq: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        if isinstance(chapter_seq, bool) or not isinstance(chapter_seq, int) or chapter_seq <= 0:
            raise ValueError(f"chapter_seq must be a positive integer, got {chapter_seq!r}")
        with _write_conn(conn) as c:
            cur = c.execute(
                """
                DELETE FROM l3_chunks
                WHERE project_id = %s AND chapter_seq = %s
                """,
                (self.project_id, chapter_seq),
            )
            return int(cur.rowcount or 0)

    def count(
        self,
        *,
        partition: str | None = _UNSET,
        vectors_only: bool = True,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        clauses = ["project_id = %s"]
        params: list[Any] = [self.project_id]
        target_partition = self._resolve_partition(partition)
        if target_partition is not None:
            clauses.append("partition = %s")
            params.append(target_partition)
        if vectors_only:
            clauses.append("embedding IS NOT NULL")
        sql = f"SELECT COUNT(*) AS cnt FROM l3_chunks WHERE {' AND '.join(clauses)}"
        with _read_conn(conn) as c:
            row = c.execute(sql, params).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def clear(
        self,
        *,
        partition: str | None = _UNSET,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        clauses = ["project_id = %s"]
        params: list[Any] = [self.project_id]
        target_partition = self._resolve_partition(partition)
        if target_partition is not None:
            clauses.append("partition = %s")
            params.append(target_partition)
        sql = f"DELETE FROM l3_chunks WHERE {' AND '.join(clauses)}"
        with _write_conn(conn) as c:
            cur = c.execute(sql, params)
            return int(cur.rowcount or 0)

    def rebuild_from(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        partition: str | None = _UNSET,
        doc_ids: list[str | None] | None = None,
        chapter_seqs: list[int | None] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[int]:
        with _write_conn(conn) as c:
            self.clear(partition=partition, conn=c)
            add_partition = None if partition is _UNSET or partition is None else partition
            return self.add(
                texts,
                metadatas,
                partition=add_partition,
                doc_ids=doc_ids,
                chapter_seqs=chapter_seqs,
                conn=c,
            )
