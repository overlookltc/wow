"""L1 compression windows are distance from the latest chapter."""
import json

from ai_novel.memory.l1_compressor import L1Compressor


def test_leveled_history_uses_age_from_latest_chapter(tmp_path):
    entries = [
        {
            "chapter_id": f"CH_{n:03d}",
            "title": f"title-{n}",
            "summary_200": f"summary-{n}",
        }
        for n in range(1, 61)
    ]
    buffer = tmp_path / "l1_buffer"
    buffer.mkdir()
    (buffer / "chapter_summaries.json").write_text(
        json.dumps({"entries": entries}, ensure_ascii=False),
        encoding="utf-8",
    )

    history = L1Compressor(tmp_path).get_leveled_history()
    level0_ids = [e["chapter_id"] for e in history["level0_full"]]
    level3_blob = json.dumps(history["level3_era_agg"], ensure_ascii=False)

    assert level0_ids == ["CH_056", "CH_057", "CH_058", "CH_059", "CH_060"]
    assert "CH_001" not in level0_ids
    assert "CH_060" not in level3_blob
