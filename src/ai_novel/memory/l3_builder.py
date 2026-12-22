"""PostgreSQL + pgvector L3 semantic index builder."""
from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.vector_store import VectorStore
from ai_novel.utils import sentence_ends, validate_path_segment

logger = logging.getLogger(__name__)

# About 140 words, well inside the model's 512 tokens. Chunks of 1,200 to 2,000 characters found
# the right passage of a real chapter less often.
_CHUNK_MAX_CHARS = 800
# What index_chapter writes. Keyword documents (L3Index) share the table and never have a vector.
_PARTITIONS = ("events", "claims", "summary", "prose")


def _extract_chapter_seq(chapter_id: str) -> int | None:
    match = re.search(r"(\d+)\s*$", str(chapter_id or "").strip())
    if match is None:
        return None
    seq = int(match.group(1))
    return seq if seq > 0 else None


@contextmanager
def _write_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.transaction() as pooled:
        yield pooled


class L3Builder:
    """Builds and maintains the semantic index (L3) from chapter summaries
    and prose text chunks using PostgreSQL + pgvector storage."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._store = VectorStore(self.project_id)
        self._l1 = L1Buffer(self.project_id)

    def _load_summaries(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._l1.get_chapter_summaries(conn=conn)

    def index_chapter(
        self,
        chapter_id: str,
        prose: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        chapter_seq = _extract_chapter_seq(chapter_id)
        summaries = self._load_summaries(conn=conn)
        summary_entry = None
        for s in summaries:
            if s.get("chapter_id") == chapter_id:
                summary_entry = s
                break

        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []
        chapter_seqs: list[int | None] = []

        if summary_entry:
            for evt in summary_entry.get("key_events", []):
                texts.append(json.dumps(evt, ensure_ascii=False, allow_nan=False))
                metadatas.append(
                    {
                        "partition": "events",
                        "chapter_id": chapter_id,
                        "event_type": evt.get("event_type", ""),
                        "characters": evt.get("characters_involved", []),
                        "location": evt.get("location", ""),
                        "seed_id": evt.get("trigger_seed"),
                    }
                )
                chapter_seqs.append(chapter_seq)

            for claim in summary_entry.get("claims") or []:
                speaker = claim.get("speaker") or "Someone"
                texts.append(f"{speaker} claims, unproven: {claim.get('claim', '')}")
                metadatas.append({"partition": "claims", "chapter_id": chapter_id})
                chapter_seqs.append(chapter_seq)

            summary_text = summary_entry.get("summary_200", "")
            if summary_text:
                texts.append(summary_text)
                metadatas.append(
                    {
                        "partition": "summary",
                        "chapter_id": chapter_id,
                    }
                )
                chapter_seqs.append(chapter_seq)

        chunks = self._chunk_text(prose)
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 20:
                continue
            texts.append(chunk)
            metadatas.append(
                {
                    "partition": "prose",
                    "chapter_id": chapter_id,
                    "chunk_index": i,
                }
            )
            chapter_seqs.append(chapter_seq)

        with _write_conn(conn) as c:
            if chapter_seq is not None:
                removed = self._store.delete_chapter(chapter_seq, conn=c)
            else:
                removed = self._store.delete_where("chapter_id", chapter_id, partition=None, conn=c)
            if removed:
                logger.info("L3 replaced %d existing entries for %s", removed, chapter_id)
            if texts:
                self._store.add(
                    texts,
                    metadatas,
                    chapter_seqs=chapter_seqs,
                    conn=c,
                )
                logger.info("L3 indexed %d chunks for %s", len(texts), chapter_id)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._store.search(
            query,
            top_k=top_k,
            filter_dict=filter_dict,
            partition=None,
            conn=conn,
        )

    def count(self, conn: psycopg.Connection[Any] | None = None) -> int:
        return self._store.count(partition=None, conn=conn)

    def missing_vectors(self, conn: psycopg.Connection[Any] | None = None) -> int:
        """Passages that searches skip because the embedding model changed after they were indexed."""
        return sum(
            self._store.count(partition=part, vectors_only=False, conn=conn) - self._store.count(partition=part, conn=conn)
            for part in _PARTITIONS
        )

    def rebuild_published(self, conn: psycopg.Connection[Any] | None = None) -> int:
        """Index the published chapters again and return how many there are."""
        with _write_conn(conn) as c:
            chapters = ChapterRepository().list_chapters(self.project_id, conn=c)
            self.rebuild_all([(chapter.chapter_id, chapter.content) for chapter in chapters], conn=c)
        return len(chapters)

    def rebuild_all(
        self,
        chapters: list[tuple[str, str]],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        with _write_conn(conn) as c:
            for part in _PARTITIONS:
                self._store.clear(partition=part, conn=c)
            for chapter_id, prose in chapters:
                self.index_chapter(chapter_id, prose, conn=c)

    @staticmethod
    def _split_overlong(paragraph: str) -> list[str]:
        pieces: list[str] = []
        buffer = ""
        ends = {*sentence_ends(paragraph), *(match.end() for match in re.finditer("[。！？]", paragraph)), len(paragraph)}
        start = 0
        for end in sorted(ends):
            sentence = paragraph[start:end]
            start = end
            if len(sentence) > _CHUNK_MAX_CHARS:
                if buffer:
                    pieces.append(buffer)
                    buffer = ""
                while len(sentence) > _CHUNK_MAX_CHARS:
                    cut = sentence.rfind(" ", 0, _CHUNK_MAX_CHARS) + 1 or _CHUNK_MAX_CHARS
                    pieces.append(sentence[:cut])
                    sentence = sentence[cut:]
                buffer = sentence
            elif buffer and len(buffer) + len(sentence) > _CHUNK_MAX_CHARS:
                pieces.append(buffer)
                buffer = sentence
            else:
                buffer += sentence
        if buffer:
            pieces.append(buffer)
        return pieces

    @staticmethod
    def _chunk_text(prose: str) -> list[str]:
        if not isinstance(prose, str) or not prose.strip():
            return []
        paragraphs = [p.strip() for p in re.split(r"\n+", prose) if p.strip()]
        pieces: list[str] = []
        for para in paragraphs:
            if len(para) <= _CHUNK_MAX_CHARS:
                pieces.append(para)
            else:
                pieces.extend(L3Builder._split_overlong(para))
        chunks: list[str] = []
        current = ""
        for para in pieces:
            if current and len(current) + 1 + len(para) > _CHUNK_MAX_CHARS:
                chunks.append(current)
                current = para
            else:
                current = para if not current else current + "\n" + para
        if current:
            chunks.append(current)
        return chunks
