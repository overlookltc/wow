import json
from pathlib import Path
from typing import Any


from ai_novel.utils import atomic_write_json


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

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.compress_dir = self.root / "l1_buffer"
        self.compress_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path = self.compress_dir / "compressed_history.json"

    def _load_summaries(self) -> list[dict[str, Any]]:
        summaries_path = self.compress_dir / "chapter_summaries.json"
        if not summaries_path.exists():
            return []
        data = json.loads(summaries_path.read_text(encoding="utf-8"))
        return data.get("entries", [])

    def _extract_seq(self, entry: dict[str, Any]) -> int:
        cid = entry.get("chapter_id", "CH_000")
        try:
            return int(cid.split("_")[-1])
        except (ValueError, IndexError):
            return 0

    def get_leveled_history(self) -> dict[str, Any]:
        summaries = self._load_summaries()
        summaries.sort(key=self._extract_seq)

        level0 = []
        level1 = []
        level2 = []
        level3 = []
        max_seq = self._extract_seq(summaries[-1]) if summaries else 0

        for entry in summaries:
            seq = self._extract_seq(entry)
            if seq <= 0:
                continue
            # 1 = latest chapter. Bands follow the class docstring, not absolute seq.
            rank = max_seq - seq + 1

            if rank >= self.LEVEL_3_START:
                level3.append(entry)
            elif rank >= self.LEVEL_2_START:
                level2.append(entry)
            elif rank >= self.LEVEL_1_START:
                level1.append(entry)
            else:
                level0.append(entry)

        # Level 0: keep only last N full summaries
        level0 = level0[-self.LEVEL_0_WINDOW:]

        # Level 1: keep summary_200 strings
        level1_slim = []
        for e in level1:
            summary = e.get("summary_200") or e.get("title", "")
            level1_slim.append({
                "chapter_id": e.get("chapter_id"),
                "summary": summary,
            })

        # Level 2: aggregate into volume summaries
        level2_agg = self._aggregate_by_volume(level2)

        # Level 3: aggregate into era summaries
        level3_agg = self._aggregate_by_volume(level3)

        return {
            "level0_full": level0,
            "level1_summaries": level1_slim,
            "level2_volume_agg": level2_agg,
            "level3_era_agg": level3_agg,
        }

    def _aggregate_by_volume(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not entries:
            return []
        titles = []
        texts = []
        first_ch = None
        last_ch = None
        for e in entries:
            cid = e.get("chapter_id", "")
            texts.append(e.get("summary_200", ""))
            titles.append(e.get("title", ""))
            if first_ch is None:
                first_ch = cid
            last_ch = cid
        return [{
            "chapter_range": f"{first_ch} - {last_ch}",
            "chapter_count": len(entries),
            "aggregate_summary": " ".join(texts)[:500],
        }]

    def save(self) -> None:
        leveled = self.get_leveled_history()
        atomic_write_json(self._cache_path, leveled, ensure_ascii=False)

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
        cached_latest = level0[-1].get("chapter_id") if level0 and isinstance(level0[-1], dict) else None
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

    def load(self) -> dict[str, Any]:
        if self._cache_path.exists():
            try:
                cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                cache = None
            if isinstance(cache, dict) and self._cache_matches_summaries(cache, self._load_summaries()):
                return cache
        return self.get_leveled_history()
