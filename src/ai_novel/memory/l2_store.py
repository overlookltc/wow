"""PostgreSQL-backed store for L2 global state documents (``l2_documents``)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from ai_novel.db.pg_pool import PGPool
from ai_novel.models import AMSDocument
from ai_novel.utils import validate_path_segment

_SELECT_COLUMNS = """
    ams_version, agent_id, module_name, module_type, update_timestamp,
    updated_by, data_freshness, downstream_dependencies, upstream_dependencies,
    payload
"""

_DEFAULT_MODULE_SPECS: tuple[tuple[str, str], ...] = (
    ("world-builder", "World_Codex"),
    ("genre-specialist", "Genre_Engine"),
    ("character-psychologist", "Psycho_Matrix"),
    ("narrative-designer", "Story_Graph"),
    ("dialog-specialist", "Voice_Fingerprints"),
    ("editor", "Prose_Style_Guide"),
    ("beta-reader", "QA_Thresholds"),
    ("book-critic", "Thematic_Anchor"),
    ("cover-designer", "Visual_DNA"),
    ("character-psychologist", "Character_Graph"),
    ("timeline-engine", "Timeline_Engine"),
    ("pov-registry", "POV_Registry"),
    ("tension-tracker", "Tension_Architecture"),
)


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _jsonb_dict(value: dict[str, Any]) -> Jsonb:
    if not isinstance(value, dict):
        raise ValueError(f"Expected dict for JSONB payload, got {type(value).__name__}.")
    return Jsonb(value, dumps=_strict_json_dumps)


def _to_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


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


def is_ams_document(document: dict[str, Any]) -> bool:
    return (
        isinstance(document.get("payload"), dict)
        and "ams_version" in document
        and "module_name" in document
    )


def coerce_ams_business(
    document: dict[str, Any],
    defaults: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return the AMS envelope, if any, and the business dict callers mutate."""
    if is_ams_document(document):
        business = document["payload"]
        envelope: dict[str, Any] | None = document
    elif any(key in document for key in ("ams_version", "module_name", "module_type", "payload")):
        raise ValueError("Invalid AMS document structure")
    else:
        business = document
        envelope = None
    for key, value in defaults.items():
        if key not in business:
            business[key] = value
    return envelope, business


def _row_to_ams_document(project_id: str, row: dict[str, Any]) -> AMSDocument:
    module_name = row["module_name"]
    payload = row["payload"]
    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid L2 payload for project '{project_id}', module '{module_name}': "
            f"expected JSON object, got {type(payload).__name__}"
        )
    try:
        return AMSDocument(
            ams_version=row["ams_version"],
            agent_id=row["agent_id"],
            module_name=module_name,
            module_type=row["module_type"],
            update_timestamp=_to_utc(row["update_timestamp"]),
            updated_by=row["updated_by"],
            data_freshness=row["data_freshness"],
            downstream_dependencies=list(row["downstream_dependencies"] or []),
            upstream_dependencies=list(row["upstream_dependencies"] or []),
            payload=payload,
        )
    except ValidationError as exc:
        raise ValueError(
            f"Failed to read L2 module '{module_name}' for project '{project_id}': {exc}"
        ) from exc


class L2Store:
    """Stateless PostgreSQL gateway for a project's ``l2_documents`` rows."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")

    def write(
        self,
        doc: AMSDocument,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(doc, AMSDocument):
            raise TypeError(f"Expected AMSDocument, got {type(doc).__name__}")
        module_name = validate_path_segment(doc.module_name, field_name="module_name")
        payload_jsonb = _jsonb_dict(doc.payload)
        updated_at = _to_utc(doc.update_timestamp)
        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO l2_documents (
                    project_id, module_name, ams_version, agent_id, module_type,
                    updated_by, data_freshness, downstream_dependencies,
                    upstream_dependencies, payload, update_timestamp
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (project_id, module_name) DO UPDATE SET
                    ams_version = EXCLUDED.ams_version,
                    agent_id = EXCLUDED.agent_id,
                    module_type = EXCLUDED.module_type,
                    updated_by = EXCLUDED.updated_by,
                    data_freshness = EXCLUDED.data_freshness,
                    downstream_dependencies = EXCLUDED.downstream_dependencies,
                    upstream_dependencies = EXCLUDED.upstream_dependencies,
                    payload = EXCLUDED.payload,
                    update_timestamp = EXCLUDED.update_timestamp
                """,
                (
                    self.project_id,
                    module_name,
                    doc.ams_version,
                    doc.agent_id,
                    doc.module_type,
                    doc.updated_by,
                    doc.data_freshness,
                    list(doc.downstream_dependencies or []),
                    list(doc.upstream_dependencies or []),
                    payload_jsonb,
                    updated_at,
                ),
            )

    def read(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> AMSDocument | None:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        with _read_conn(conn) as c:
            row = c.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM l2_documents
                WHERE project_id = %s AND module_name = %s
                """,
                (self.project_id, safe_module),
            ).fetchone()
        if row is None:
            return None
        return _row_to_ams_document(self.project_id, row)

    def read_payload(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        doc = self.read(module_name, conn=conn)
        return dict(doc.payload) if doc else {}

    def read_all(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, AMSDocument]:
        with _read_conn(conn) as c:
            rows = c.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM l2_documents
                WHERE project_id = %s
                ORDER BY module_name ASC
                """,
                (self.project_id,),
            ).fetchall()
        return {row["module_name"]: _row_to_ams_document(self.project_id, row) for row in rows}

    def delete(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        with _write_conn(conn) as c:
            row = c.execute(
                """
                DELETE FROM l2_documents
                WHERE project_id = %s AND module_name = %s
                RETURNING module_name
                """,
                (self.project_id, safe_module),
            ).fetchone()
        return row is not None

    def clear(self, conn: psycopg.Connection[Any] | None = None) -> int:
        with _write_conn(conn) as c:
            cur = c.execute(
                "DELETE FROM l2_documents WHERE project_id = %s",
                (self.project_id,),
            )
            return int(cur.rowcount or 0)

    @staticmethod
    def directory_size_bytes(
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        """Return total JSONB payload storage bytes for ``project_id`` in ``l2_documents``."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT COALESCE(SUM(pg_column_size(payload)), 0) AS total_bytes
                FROM l2_documents
                WHERE project_id = %s
                """,
                (safe_id,),
            ).fetchone()
        return int(row["total_bytes"]) if row is not None else 0

    def list_modules(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[str]:
        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT module_name
                FROM l2_documents
                WHERE project_id = %s
                ORDER BY module_name ASC
                """,
                (self.project_id,),
            ).fetchall()
        return [row["module_name"] for row in rows]

    def filter(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = self.read_payload(module_name, conn=conn)
        if module_name == "Character_Graph":
            characters = kwargs.get("characters")
            if characters:
                nodes = payload.get("nodes", [])
                char_set = set(characters)
                matched = [
                    n
                    for n in nodes
                    if isinstance(n, dict)
                    and (n.get("char_id") in char_set or n.get("name") in char_set)
                ]
                if matched:
                    matched_ids = {
                        cid
                        for n in matched
                        if isinstance((cid := n.get("char_id")), str) and cid
                    }
                    payload["nodes"] = matched
                    edges = payload.get("edges", [])
                    if not isinstance(edges, list):
                        edges = []
                    payload["edges"] = [
                        e
                        for e in edges
                        if isinstance(e, dict)
                        and (e.get("from_id") in matched_ids or e.get("to_id") in matched_ids)
                    ]
        return payload

    def init_defaults(
        self,
        _project_id: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        with _write_conn(conn) as c:
            for agent_id, module_name in _DEFAULT_MODULE_SPECS:
                doc = AMSDocument(
                    agent_id=agent_id,
                    module_name=module_name,
                    module_type="L2_GLOBAL_STATE",
                    update_timestamp=now,
                    updated_by="system",
                    payload={},
                )
                self.write(doc, conn=c)
