"""Stage 1 regression tests (PG-backed): storage fail-closed, atomic commit guards, rollback."""
from __future__ import annotations

from typing import Any

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import BeatSheet, ChapterSummary, KeyEvent
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


def _chapter_result(chapter_seq: int, *, prose: str | None = None) -> dict[str, Any]:
    if prose is None:
        prose = f"第{chapter_seq}章正文内容足够长，用于通过正文长度阈值。" * 6
    beat = BeatSheet(
        chapter_id=f"CH_{chapter_seq:03d}",
        chapter_title=f"第{chapter_seq}章",
        structural_role="SETUP",
        tension_profile={"chapter_average": 4},
    )
    return {
        "chapter_seq": chapter_seq,
        "n5_beat_sheet": beat,
        "n7_prose": prose,
        "chapter_summary": ChapterSummary(
            chapter_id=f"CH_{chapter_seq:03d}",
            title=f"第{chapter_seq}章",
            summary_200=f"第{chapter_seq}章摘要",
            key_events=[
                KeyEvent(
                    event_type="battle",
                    characters_involved=["林风"],
                    location="古镇",
                    outcome=f"第{chapter_seq}章发生战斗",
                )
            ],
        ),
        "n3_character_audit": {"consistency_score": 8, "veto_power_exercised": False, "character_states": {}},
        "n4_narrative_decision": {},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {"thematic_alignment": 8}},
        "n10_cover_output": {},
    }


def _seed(pid: str = "proj", *, status: str = "serializing", current_chapter: int = 0) -> None:
    create_project(
        pid,
        status=status,
        title=f"Title-{pid}",
        genre="fantasy",
        synopsis="test",
        tags=["test"],
        progress={"current_chapter": current_chapter, "total_published_words": 0},
        seed_l2=False,
    )
    L2Store(pid).init_defaults(pid)


def test_final_commit_rejects_duplicate_chapter_and_wrong_sequence(pg_pool):
    _seed("p_c05")
    orch = NovelOrchestrator(llm=lambda _prompt: "{}")
    result = _chapter_result(1)

    orch.final_commit("p_c05", result)
    assert ProjectRepository().get("p_c05").progress["current_chapter"] == 1
    ch1_before = ChapterRepository().get("p_c05", 1).content

    with pytest.raises(ValueError):
        orch.final_commit("p_c05", result)
    assert ProjectRepository().get("p_c05").progress["current_chapter"] == 1
    assert ChapterRepository().get("p_c05", 2) is None
    assert ChapterRepository().get("p_c05", 1).content == ch1_before

    _seed("p_c05_bad_seq")
    with pytest.raises(ValueError):
        orch.final_commit("p_c05_bad_seq", _chapter_result(2))
    assert ChapterRepository().get("p_c05_bad_seq", 2) is None
    assert ProjectRepository().get("p_c05_bad_seq").progress["current_chapter"] == 0


@pytest.mark.parametrize("status", ["suspended", "init", "completed"])
def test_final_commit_rejects_non_serializing_project(pg_pool, status):
    pid = f"p_c05_{status}"
    _seed(pid, status=status)
    with pytest.raises(ValueError):
        NovelOrchestrator(llm=lambda _p: "{}").final_commit(pid, _chapter_result(1))
    m = ProjectRepository().get(pid)
    assert m.status == status
    assert m.progress["current_chapter"] == 0
    assert ChapterRepository().get(pid, 1) is None


def test_final_commit_rejects_empty_prose(pg_pool):
    _seed("p_c05_empty")
    with pytest.raises(ValueError):
        NovelOrchestrator(llm=lambda _p: "{}").final_commit("p_c05_empty", _chapter_result(1, prose="   "))
    assert ChapterRepository().get("p_c05_empty", 1) is None


def test_l2_read_missing_returns_none_but_corrupt_raises(pg_pool):
    _seed("p_c07a")
    store = L2Store("p_c07a")
    assert store.read("Does_Not_Exist") is None

    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '[]'::jsonb "
            "WHERE project_id = 'p_c07a' AND module_name = 'Story_Graph'"
        )
    with pytest.raises(ValueError):
        store.read("Story_Graph")
    with pytest.raises(ValueError):
        store.read_payload("Story_Graph")

    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"bad\"'::jsonb "
            "WHERE project_id = 'p_c07a' AND module_name = 'Timeline_Engine'"
        )
    with pytest.raises(ValueError):
        store.read("Timeline_Engine")
    with pytest.raises(ValueError):
        TimelineEngine("p_c07a").save(
            {"calendar": {}, "events": [{"event_id": "EVT_001"}], "time_jumps": [], "flashback_registry": []}
        )

    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"bad\"'::jsonb "
            "WHERE project_id = 'p_c07a' AND module_name = 'POV_Registry'"
        )
    with pytest.raises(ValueError):
        POVRegistry("p_c07a").save({"pov_characters": [], "chapter_assignments": []})


def test_compressor_save_failure_rolls_back_commit(pg_pool, monkeypatch):
    pid = "p_c16"
    _seed(pid)
    orch = NovelOrchestrator(llm=lambda _p: "{}")
    orch.final_commit(pid, _chapter_result(1))
    assert ProjectRepository().get(pid).progress["current_chapter"] == 1

    def _boom(self: Any, *args: Any, **kwargs: Any) -> None:
        raise OSError("simulated compressed_history write failure")

    monkeypatch.setattr(L1Compressor, "save", _boom)
    with pytest.raises(OSError):
        orch.final_commit(pid, _chapter_result(2))

    assert ProjectRepository().get(pid).progress["current_chapter"] == 1
    assert ChapterRepository().get(pid, 2) is None
    summaries = L1Buffer(pid).get_chapter_summaries()
    assert [e["chapter_id"] for e in summaries] == ["CH_001"]
    loaded = L1Compressor(pid).load()
    assert [e["chapter_id"] for e in loaded["level0_full"]] == ["CH_001"]


def test_data_lifecycle_failure_rolls_back_commit(pg_pool, monkeypatch):
    pid = "p_c16_dl"
    _seed(pid)
    orch = NovelOrchestrator(llm=lambda _p: "{}")
    from ai_novel.memory.data_lifecycle import DataLifecycle

    def _boom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise OSError("simulated archive write failure")

    monkeypatch.setattr(DataLifecycle, "archive_if_needed", _boom)
    with pytest.raises(OSError):
        orch.final_commit(pid, _chapter_result(1))

    assert ProjectRepository().get(pid).progress["current_chapter"] == 0
    assert ChapterRepository().get(pid, 1) is None


def test_l1_compressor_load_recomputes_stale_cache(pg_pool):
    create_project("p_c16_stale")
    L2Store("p_c16_stale").init_defaults("p_c16_stale")
    buffer = L1Buffer("p_c16_stale")
    compressor = L1Compressor("p_c16_stale")
    buffer.append_chapter_summary(
        ChapterSummary(chapter_id="CH_001", title="一", summary_200="一摘要")
    )
    compressor.save()
    assert [e["chapter_id"] for e in compressor.load()["level0_full"]] == ["CH_001"]

    buffer.append_chapter_summary(
        ChapterSummary(chapter_id="CH_002", title="二", summary_200="二摘要")
    )
    fresh = L1Compressor("p_c16_stale").load()
    assert [e["chapter_id"] for e in fresh["level0_full"]] == ["CH_001", "CH_002"]
