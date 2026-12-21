"""PostgreSQL-backed 4-layer hierarchical compression for L1 chapter summaries."""
from __future__ import annotations

from typing import Any

import psycopg

from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.utils import validate_path_segment


# Older chapters share this much text, so every chapter keeps a part of its summary.
AGGREGATE_CHARS = 6000
MIN_CHAPTER_CHARS = 80


def _shorten(text: str, limit: int) -> str:
    """Cut at the end of a sentence if one falls in the second half, otherwise between words."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence = max(cut.rfind(mark) for mark in (". ", "! ", "? "))
    if sentence >= limit // 2:
        return cut[: sentence + 1]
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"


class L1Compressor:
    """4-layer hierarchical compression for L1 chapter summaries.

    Level 0 (hot)  : Last 5 chapters — full ChapterSummary
    Level 1 (warm) : Chapters 6-20 — summary_200 strings
    Level 2 (cool) : Chapters 21-50 — per-volume aggregates
    Level 3 (cold) : Chapters 51+ — per-era aggregates
    """

    LEVEL_0_WINDOW = 5
    LEVEL_1_START = 6
    LEVEL_1_END = 20
    LEVEL_2_START = 21
    LEVEL_2_END = 50
    LEVEL_3_START = 51

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._l1 = L1Buffer(self.project_id)

    def _load_summaries(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._l1.get_chapter_summaries(conn=conn)

    def _extract_seq(self, entry: dict[str, Any]) -> int:
        cid = entry.get("chapter_id", "CH_000")
        try:
            return int(str(cid).split("_")[-1])
        except (ValueError, IndexError):
            return 0

    def get_leveled_history(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        summaries = self._load_summaries(conn=conn)
        summaries.sort(key=self._extract_seq)

        level0: list[dict[str, Any]] = []
        level1: list[dict[str, Any]] = []
        level2: list[dict[str, Any]] = []
        level3: list[dict[str, Any]] = []
        max_seq = self._extract_seq(summaries[-1]) if summaries else 0

        for entry in summaries:
            seq = self._extract_seq(entry)
            if seq <= 0:
                continue
            rank = max_seq - seq + 1

            if rank >= self.LEVEL_3_START:
                level3.append(entry)
            elif rank >= self.LEVEL_2_START:
                level2.append(entry)
            elif rank >= self.LEVEL_1_START:
                level1.append(entry)
            else:
                level0.append(entry)

        level0 = level0[-self.LEVEL_0_WINDOW:]

        level1_slim = [
            {
                "chapter_id": e.get("chapter_id"),
                "summary": e.get("summary_200") or e.get("title", ""),
                **({"claims": e["claims"]} if e.get("claims") else {}),
            }
            for e in level1
        ]

        return {
            "level0_full": level0,
            "level1_summaries": level1_slim,
            "level2_volume_agg": self._aggregate_by_volume(level2),
            "level3_era_agg": self._aggregate_by_volume(level3),
        }

    def _aggregate_by_volume(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not entries:
            return []
        share = max(AGGREGATE_CHARS // len(entries), MIN_CHAPTER_CHARS)
        texts: list[str] = []
        first_ch: str | None = None
        last_ch: str | None = None
        for e in entries:
            cid = str(e.get("chapter_id", ""))
            texts.append(_shorten(str(e.get("summary_200") or ""), share))
            if first_ch is None:
                first_ch = cid
            last_ch = cid
        return [
            {
                "chapter_range": f"{first_ch} - {last_ch}",
                "chapter_count": len(entries),
                "aggregate_summary": " ".join(text for text in texts if text),
            }
        ]

    def save(self, conn: psycopg.Connection[Any] | None = None) -> None:
        leveled = self.get_leveled_history(conn=conn)
        self._l1.set_compressed_history(leveled, conn=conn)

    def _cache_matches_summaries(
        self,
        cache: dict[str, Any],
        summaries: list[dict[str, Any]],
    ) -> bool:
        valid = [e for e in summaries if self._extract_seq(e) > 0]
        valid.sort(key=self._extract_seq)
        expected_count = len(valid)
        expected_latest = valid[-1].get("chapter_id") if valid else None

        level0 = cache.get("level0_full")
        level1 = cache.get("level1_summaries")
        level2 = cache.get("level2_volume_agg")
        level3 = cache.get("level3_era_agg")
        if not all(isinstance(level, list) for level in (level0, level1, level2, level3)):
            return False
        cached_latest = (
            level0[-1].get("chapter_id")
            if level0 and isinstance(level0[-1], dict)
            else None
        )
        if cached_latest != expected_latest:
            return False
        try:
            cached_count = len(level0) + len(level1)
            for aggregate in (*level2, *level3):
                if not isinstance(aggregate, dict):
                    return False
                cached_count += int(aggregate.get("chapter_count", 0))
        except (TypeError, ValueError):
            return False
        return cached_count == expected_count

    def load(self, conn: psycopg.Connection[Any] | None = None) -> dict[str, Any]:
        cache = self._l1.get_compressed_history(conn=conn)
        summaries = self._load_summaries(conn=conn)
        if isinstance(cache, dict) and self._cache_matches_summaries(cache, summaries):
            return cache
        return self.get_leveled_history(conn=conn)
