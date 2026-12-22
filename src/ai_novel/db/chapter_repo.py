"""PostgreSQL repository and on-demand Markdown exporter for ``chapters``."""
from __future__ import annotations

import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import psycopg

from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.utils import default_chapter_title, safe_join, validate_path_segment

_VALID_STATUSES = frozenset({"draft", "published"})
_NEWLINE_RE = re.compile(r"[\r\n]+")

_FULL_COLUMNS = """
    project_id, seq, chapter_id, title, content, word_count,
    status, fallbacks, published_at, created_at
"""
_SUMMARY_COLUMNS = """
    project_id, seq, chapter_id, title, '' AS content, word_count,
    status, fallbacks, published_at, created_at
"""


def _sanitize_header_value(value: str) -> str:
    return _NEWLINE_RE.sub(" ", str(value)).strip()


def _to_utc(value: datetime | None, *, default_now: bool = True) -> datetime | None:
    if value is None:
        return datetime.now(timezone.utc) if default_now else None
    if not isinstance(value, datetime):
        raise ValueError(f"Expected datetime, got {type(value).__name__}.")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_positive_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}.")
    return value


def _validate_status(status: str) -> str:
    if status not in _VALID_STATUSES:
        raise ValueError(
            f"Invalid chapter status {status!r}; expected one of {sorted(_VALID_STATUSES)}."
        )
    return status


def _validate_fallbacks(fallbacks: list[str] | tuple[str, ...] | None) -> list[str]:
    if not fallbacks:
        return []
    cleaned: list[str] = []
    for item in fallbacks:
        if not isinstance(item, str):
            raise ValueError(f"Fallback entry must be a string, got {type(item).__name__}.")
        sanitized = _sanitize_header_value(item)
        if sanitized:
            cleaned.append(sanitized)
    return cleaned


@dataclass(frozen=True)
class ChapterRecord:
    """Domain record corresponding to a row in the PostgreSQL ``chapters`` table."""

    project_id: str
    seq: int
    chapter_id: str
    title: str
    content: str
    word_count: int
    status: str = "published"
    fallbacks: list[str] = field(default_factory=list)
    published_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _row_to_chapter(row: dict[str, Any]) -> ChapterRecord:
    published_at = _to_utc(row["published_at"])
    created_at = _to_utc(row["created_at"])
    assert published_at is not None and created_at is not None
    return ChapterRecord(
        project_id=row["project_id"],
        seq=row["seq"],
        chapter_id=row["chapter_id"],
        title=row["title"],
        content=row["content"],
        word_count=row["word_count"],
        status=row["status"],
        fallbacks=list(row["fallbacks"] or []),
        published_at=published_at,
        created_at=created_at,
    )


def _normalize_chapter(chapter: ChapterRecord) -> tuple[Any, ...]:
    if not isinstance(chapter, ChapterRecord):
        raise TypeError(f"expected ChapterRecord, got {type(chapter).__name__}")
    project_id = validate_path_segment(chapter.project_id, field_name="project_id")
    seq = _validate_positive_int(chapter.seq, field_name="seq")
    chapter_id = validate_path_segment(
        _sanitize_header_value(chapter.chapter_id or f"CH_{seq:03d}"),
        field_name="chapter_id",
    )
    if not isinstance(chapter.title, str):
        raise ValueError(f"chapter title must be a string, got {type(chapter.title).__name__}.")
    title = _sanitize_header_value(chapter.title) or default_chapter_title(seq)
    if not isinstance(chapter.content, str):
        raise ValueError(f"chapter content must be a string, got {type(chapter.content).__name__}.")
    word_count = _validate_non_negative_int(chapter.word_count, field_name="word_count")
    status = _validate_status(chapter.status)
    fallbacks = _validate_fallbacks(chapter.fallbacks)
    published_at = _to_utc(chapter.published_at)
    created_at = _to_utc(chapter.created_at)
    return (
        project_id,
        seq,
        chapter_id,
        title,
        chapter.content,
        word_count,
        status,
        fallbacks,
        published_at,
        created_at,
    )


def render_chapter_markdown(chapter: ChapterRecord) -> str:
    """Render a chapter record using the legacy ``CH_NNN.md`` frontmatter schema.

    Header fields are stripped of CR/LF characters so untrusted titles or
    fallback labels cannot inject extra frontmatter keys or break boundaries.
    """
    if not isinstance(chapter, ChapterRecord):
        raise TypeError(f"expected ChapterRecord, got {type(chapter).__name__}")
    seq = _validate_positive_int(chapter.seq, field_name="seq")
    chapter_id = _sanitize_header_value(chapter.chapter_id or f"CH_{seq:03d}")
    title = _sanitize_header_value(chapter.title) or default_chapter_title(seq)
    word_count = _validate_non_negative_int(chapter.word_count, field_name="word_count")
    status = _validate_status(chapter.status)
    published_dt = _to_utc(chapter.published_at)
    assert published_dt is not None
    published_at = published_dt.isoformat()
    fallbacks = sorted(_validate_fallbacks(chapter.fallbacks))

    lines = [
        "---",
        f"chapter_id: {chapter_id}",
        f"title: {title}",
        f"word_count: {word_count}",
        f"published_at: {published_at}",
        f"status: {status}",
    ]
    if fallbacks:
        lines.append("fallbacks: " + ", ".join(fallbacks))
    lines.extend(["---", "", chapter.content, ""])
    return "\n".join(lines)


def export_project_chapters(
    project_id: str,
    out_dir: Path | str,
    *,
    conn: psycopg.Connection[Any] | None = None,
) -> list[Path]:
    """Read-only export of all published chapters for ``project_id`` to ``CH_NNN.md``.

    Raises ``LookupError`` when the project does not exist in PostgreSQL.
    Returns the list of written file paths in ascending chapter order.
    """
    safe_id = validate_path_segment(project_id, field_name="project_id")
    project = ProjectRepository().get(safe_id, conn=conn)
    if project is None:
        raise LookupError(f"Project not found: {safe_id}")

    chapters = ChapterRepository().list_chapters(
        safe_id,
        published_only=True,
        include_content=True,
        conn=conn,
    )
    if not chapters:
        return []

    target_dir = Path(out_dir)
    if target_dir.is_symlink():
        raise ValueError(f"Refusing to export into symlink directory: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = target_dir.resolve()

    written: list[Path] = []
    for chapter in chapters:
        filename = f"CH_{chapter.seq:03d}.md"
        raw_dest = resolved_dir / filename
        if raw_dest.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink file: {raw_dest}")
        dest = safe_join(resolved_dir, filename)
        markdown = render_chapter_markdown(chapter)
        fd, tmp_name = tempfile.mkstemp(prefix=f"{filename}.", suffix=".tmp", dir=resolved_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(markdown)
            os.replace(tmp_name, dest)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        written.append(dest)
    return written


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


class ChapterRepository:
    """Stateless PostgreSQL repository for the ``chapters`` table."""

    def save(
        self,
        chapter: ChapterRecord,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ChapterRecord:
        params = _normalize_chapter(chapter)
        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                INSERT INTO chapters (
                    project_id, seq, chapter_id, title, content, word_count,
                    status, fallbacks, published_at, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_FULL_COLUMNS}
                """,
                params,
            ).fetchone()
        return _row_to_chapter(row)

    def upsert(
        self,
        chapter: ChapterRecord,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ChapterRecord:
        params = _normalize_chapter(chapter)
        with _write_conn(conn) as c:
            row = c.execute(
                f"""
                INSERT INTO chapters (
                    project_id, seq, chapter_id, title, content, word_count,
                    status, fallbacks, published_at, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (project_id, seq) DO UPDATE SET
                    chapter_id = EXCLUDED.chapter_id,
                    title = EXCLUDED.title,
                    content = EXCLUDED.content,
                    word_count = EXCLUDED.word_count,
                    status = EXCLUDED.status,
                    fallbacks = EXCLUDED.fallbacks,
                    published_at = EXCLUDED.published_at
                RETURNING {_FULL_COLUMNS}
                """,
                params,
            ).fetchone()
        return _row_to_chapter(row)

    def get(
        self,
        project_id: str,
        seq: int,
        *,
        published_only: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ChapterRecord | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        valid_seq = _validate_positive_int(seq, field_name="seq")
        sql = f"SELECT {_FULL_COLUMNS} FROM chapters WHERE project_id = %s AND seq = %s"
        params: list[Any] = [safe_id, valid_seq]
        if published_only:
            sql += " AND status = 'published'"
        with _read_conn(conn) as c:
            row = c.execute(sql, params).fetchone()
        return _row_to_chapter(row) if row is not None else None

    def get_latest(
        self,
        project_id: str,
        *,
        published_only: bool = True,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ChapterRecord | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        sql = f"SELECT {_FULL_COLUMNS} FROM chapters WHERE project_id = %s"
        if published_only:
            sql += " AND status = 'published'"
        sql += " ORDER BY seq DESC LIMIT 1"
        with _read_conn(conn) as c:
            row = c.execute(sql, (safe_id,)).fetchone()
        return _row_to_chapter(row) if row is not None else None

    def recent_texts(
        self,
        project_id: str,
        *,
        before_seq: int,
        limit: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[str]:
        """The last published chapters before ``before_seq``, oldest first."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        valid_seq = _validate_positive_int(before_seq, field_name="before_seq")
        valid_limit = _validate_non_negative_int(limit, field_name="limit")
        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT content FROM chapters
                WHERE project_id = %s AND seq < %s AND status = 'published'
                ORDER BY seq DESC LIMIT %s
                """,
                (safe_id, valid_seq, valid_limit),
            ).fetchall()
        return [row["content"] for row in reversed(rows)]

    def list_chapters(
        self,
        project_id: str,
        *,
        published_only: bool = True,
        limit: int | None = None,
        offset: int = 0,
        include_content: bool = True,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[ChapterRecord]:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        valid_offset = _validate_non_negative_int(offset, field_name="offset")
        if limit is not None:
            valid_limit = _validate_non_negative_int(limit, field_name="limit")
        else:
            valid_limit = None

        cols = _FULL_COLUMNS if include_content else _SUMMARY_COLUMNS
        sql = f"SELECT {cols} FROM chapters WHERE project_id = %s"
        params: list[Any] = [safe_id]
        if published_only:
            sql += " AND status = 'published'"
        sql += " ORDER BY seq ASC"
        if valid_limit is not None:
            sql += " LIMIT %s"
            params.append(valid_limit)
        if valid_offset:
            sql += " OFFSET %s"
            params.append(valid_offset)

        with _read_conn(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [_row_to_chapter(r) for r in rows]

    def count_words(
        self,
        project_id: str,
        *,
        published_only: bool = True,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        sql = "SELECT COALESCE(SUM(word_count), 0) AS total_words FROM chapters WHERE project_id = %s"
        if published_only:
            sql += " AND status = 'published'"
        with _read_conn(conn) as c:
            row = c.execute(sql, (safe_id,)).fetchone()
        return int(row["total_words"]) if row is not None else 0

    def delete(
        self,
        project_id: str,
        seq: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        valid_seq = _validate_positive_int(seq, field_name="seq")
        with _write_conn(conn) as c:
            row = c.execute(
                "DELETE FROM chapters WHERE project_id = %s AND seq = %s RETURNING seq",
                (safe_id, valid_seq),
            ).fetchone()
        return row is not None
