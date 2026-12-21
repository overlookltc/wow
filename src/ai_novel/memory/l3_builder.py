import json
import logging
import re
from pathlib import Path
from typing import Any


from ai_novel.memory.vector_store import VectorStore

logger = logging.getLogger(__name__)

_CHUNK_MAX_CHARS = 800


class L3Builder:
    """Builds and maintains the semantic index (L3) from chapter summaries
    and prose text chunks using FAISS vector storage."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.index_dir = self.root / "l3_rag_index"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._store = VectorStore(self.index_dir)
        self._summaries_path = self.root / "l1_buffer" / "chapter_summaries.json"

    def _load_summaries(self) -> list[dict[str, Any]]:
        if not self._summaries_path.exists():
            return []
        data = json.loads(self._summaries_path.read_text(encoding="utf-8"))
        return data.get("entries", [])

    def index_chapter(self, chapter_id: str, prose: str) -> None:
        summaries = self._load_summaries()
        summary_entry = None
        for s in summaries:
            if s.get("chapter_id") == chapter_id:
                summary_entry = s
                break

        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []

        if summary_entry:
            for evt in summary_entry.get("key_events", []):
                texts.append(json.dumps(evt, ensure_ascii=False))
                metadatas.append({
                    "partition": "events",
                    "chapter_id": chapter_id,
                    "event_type": evt.get("event_type", ""),
                    "characters": evt.get("characters_involved", []),
                    "location": evt.get("location", ""),
                    "seed_id": evt.get("trigger_seed"),
                })

            summary_text = summary_entry.get("summary_200", "")
            if summary_text:
                texts.append(summary_text)
                metadatas.append({
                    "partition": "summary",
                    "chapter_id": chapter_id,
                })

        chunks = self._chunk_text(prose)
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 20:
                continue
            texts.append(chunk)
            metadatas.append({
                "partition": "prose",
                "chapter_id": chapter_id,
                "chunk_index": i,
            })

        # Idempotent: re-indexing a chapter replaces its previous entries.
        removed = self._store.delete_where("chapter_id", chapter_id)
        if removed:
            logger.info("L3 replaced %d existing entries for %s", removed, chapter_id)
        if texts:
            self._store.add(texts, metadatas)
            logger.info("L3 indexed %d chunks for %s", len(texts), chapter_id)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._store.search(query, top_k=top_k, filter_dict=filter_dict)

    def count(self) -> int:
        return self._store.count()

    def rebuild_all(self, chapters: list[tuple[str, str]]) -> None:
        self._store.clear()
        for chapter_id, prose in chapters:
            self.index_chapter(chapter_id, prose)

    @staticmethod
    def _split_overlong(paragraph: str) -> list[str]:
        pieces: list[str] = []
        buffer = ""
        for sentence in re.split(r"(?<=[。！？.!?])", paragraph):
            if not sentence:
                continue
            if len(sentence) > _CHUNK_MAX_CHARS:
                if buffer:
                    pieces.append(buffer)
                    buffer = ""
                for start in range(0, len(sentence), _CHUNK_MAX_CHARS):
                    pieces.append(sentence[start:start + _CHUNK_MAX_CHARS])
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
