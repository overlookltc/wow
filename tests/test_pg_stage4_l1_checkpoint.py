"""Stage P4-2 PG tests: L1Buffer, L1Compressor, and CheckpointManager."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument, ChapterSummary, ProjectManifest


def _create_project(project_id: str = "book_p4_l1") -> str:
    manifest = ProjectManifest(
        project_id=project_id,
        status="serializing",
        title="L1 测试书",
        genre="fantasy",
        created_at=datetime.now(timezone.utc),
    )
    ProjectRepository().create(manifest)
    return project_id


def _make_summary(seq: int, title: str | None = None) -> ChapterSummary:
    cid = f"CH_{seq:03d}"
    return ChapterSummary(
        chapter_id=cid,
        title=title or f"第{seq}章",
        summary_200=f"第{seq}章核心摘要内容",
    )


def test_l1_buffer_sliding_windows_and_limits(pg_pool):
    pid = _create_project()
    buf = L1Buffer(pid)

    assert buf.get_recent_beat_sheets(3) == []
    assert buf.get_recent_events(5) == []
    assert buf.get_recent_prose(2) == []
    assert buf.get_recent_beat_sheets(0) == []
    assert buf.get_recent_events(-1) == []
    assert buf.get_recent_prose(0) == []

    for i in range(1, 8):
        buf.append_beat_sheet(f"CH_{i:03d}", {"i": i}, {"d": i})
    assert [b["chapter_id"] for b in buf.get_recent_beat_sheets(10)] == [
        "CH_003", "CH_004", "CH_005", "CH_006", "CH_007"
    ]
    assert [b["chapter_id"] for b in buf.get_recent_beat_sheets(2)] == ["CH_006", "CH_007"]

    for i in range(1, 20):
        buf.append_event(f"evt_{i}")
    events = buf.get_recent_events(20)
    assert len(events) == 15
    assert events[0] == "evt_5"
    assert events[-1] == "evt_19"

    for i in range(1, 6):
        buf.append_prose(f"CH_{i:03d}", f"excerpt_{i}")
    prose = buf.get_recent_prose(10)
    assert [p["chapter_id"] for p in prose] == ["CH_003", "CH_004", "CH_005"]

    # Strict JSONB rejects NaN.
    with pytest.raises(ValueError):
        buf.append_beat_sheet("CH_008", {"x": float("nan")}, {})


def test_l1_buffer_concurrent_appends_preserve_window(pg_pool):
    pid = _create_project("book_p4_l1_conc")
    buf = L1Buffer(pid)

    def _append(idx: int) -> None:
        buf.append_event(f"concurrent_evt_{idx}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_append, range(12)))

    events = buf.get_recent_events(20)
    assert len(events) == 12
    assert set(events) == {f"concurrent_evt_{i}" for i in range(12)}


def test_l1_buffer_chapter_summaries_and_range_query(pg_pool):
    pid = _create_project("book_p4_sum")
    buf = L1Buffer(pid)

    for seq in (1, 2, 5, 10):
        buf.append_chapter_summary(_make_summary(seq))

    all_sums = buf.get_chapter_summaries()
    assert [s["chapter_id"] for s in all_sums] == ["CH_001", "CH_002", "CH_005", "CH_010"]

    ranged = buf.get_chapter_summaries(chapter_range=(2, 5))
    assert [s["chapter_id"] for s in ranged] == ["CH_002", "CH_005"]

    # Upsert updates same chapter_seq idempotently.
    buf.append_chapter_summary(_make_summary(5, title="第5章修订"))
    updated = buf.get_chapter_summaries(chapter_range=(5, 5))
    assert len(updated) == 1
    assert updated[0]["title"] == "第5章修订"

    # Rollback test via injected conn.
    with pytest.raises(RuntimeError, match="abort"):
        with pg_pool.transaction() as conn:
            buf.append_chapter_summary(_make_summary(11), conn=conn)
            raise RuntimeError("abort")
    assert len(buf.get_chapter_summaries()) == 4


def test_l1_compressor_levels_cache_and_invalidation(pg_pool):
    pid = _create_project("book_p4_comp")
    buf = L1Buffer(pid)
    comp = L1Compressor(pid)

    assert comp.load()["level0_full"] == []

    for seq in range(1, 56):
        buf.append_chapter_summary(_make_summary(seq))

    comp.save()
    cached = buf.get_compressed_history()
    assert cached is not None
    assert len(cached["level0_full"]) == 5
    assert cached["level0_full"][-1]["chapter_id"] == "CH_055"
    assert len(cached["level1_summaries"]) == 15
    assert cached["level2_volume_agg"][0]["chapter_count"] == 30
    assert cached["level3_era_agg"][0]["chapter_count"] == 5

    # Cache hit returns matching leveled history.
    assert comp.load() == cached

    # Adding a new chapter invalidates stale cache and recomputes.
    buf.append_chapter_summary(_make_summary(56))
    recomputed = comp.load()
    assert recomputed["level0_full"][-1]["chapter_id"] == "CH_056"
    assert recomputed["level3_era_agg"][0]["chapter_count"] == 6


def test_checkpoint_manager_save_atomic_restore_and_rollback(pg_pool):
    pid = _create_project("book_p4_ckpt")
    l2 = L2Store(pid)
    ckpt = CheckpointManager(pid)

    l2.write(
        AMSDocument(
            agent_id="world-builder",
            module_name="World_Codex",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"era": "v1"},
        )
    )
    l2.write(
        AMSDocument(
            agent_id="narrative-designer",
            module_name="Story_Graph",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"arc": "v1"},
        )
    )

    assert ckpt.save(3, state={"cursor": "ch3"}) == 3
    assert ckpt.list_checkpoints() == [3]

    # Mutate live L2 and add an extra module after checkpoint.
    l2.write(
        AMSDocument(
            agent_id="world-builder",
            module_name="World_Codex",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"era": "v2"},
        )
    )
    l2.write(
        AMSDocument(
            agent_id="editor",
            module_name="Extra_Temp",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"temp": True},
        )
    )

    restored_state = ckpt.restore(3)
    assert restored_state == {"cursor": "ch3"}
    assert l2.read_payload("World_Codex") == {"era": "v1"}
    assert l2.read_payload("Story_Graph") == {"arc": "v1"}
    assert l2.read("Extra_Temp") is None

    # Missing checkpoint raises FileNotFoundError and leaves live data intact.
    with pytest.raises(FileNotFoundError):
        ckpt.restore(99)
    assert l2.read_payload("World_Codex") == {"era": "v1"}

    # Corrupt snapshot fails BEFORE wiping live L2 rows (atomicity).
    with pg_pool.transaction() as conn:
        conn.execute(
            """
            UPDATE checkpoints
            SET l2_snapshot = '{"Broken": {"not": "ams"}}'::jsonb
            WHERE project_id = %s AND chapter_seq = 3
            """,
            (pid,),
        )
    with pytest.raises(ValueError):
        ckpt.restore(3)
    assert l2.read_payload("World_Codex") == {"era": "v1"}
    assert l2.read_payload("Story_Graph") == {"arc": "v1"}
