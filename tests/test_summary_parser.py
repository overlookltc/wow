"""N7 [SUMMARY_JSON] near-miss shapes (as produced by DeepSeek in a real run)
are mapped instead of discarding the whole summary."""
import json
import logging

from ai_novel.agents.nodes import make_n7_editor
from ai_novel.agents.summary_parser import coerce_chapter_summary
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import _resolve_chapter_title

# Shapes taken from the real-run validation errors.
REAL_RUN_SUMMARY = {
    "chapter_id": "CH_001",
    "title": "断供倒计时",
    "summary_200": "陈砚在断供前三十七小时改写灵根……",
    "key_events": [{"event_type": "discovery", "characters_involved": ["陈砚"], "outcome": "发现只读日志"}],
    "state_changes": {
        "character_deltas": [{"id": "陈砚", "stress_level": 8}],
        "location_deltas": [{"location": "霓渊-下环", "change": "执法堂缉拿定位"}],
        "seed_deltas": [
            {"id": "SED_005", "change": "首次出现异常日志，尚未解读来源"},
            {"seed": "SED_001", "status": "foreshadowed"},
            {"note": "no id at all"},
        ],
    },
    "unresolved_threads": ["谁在追踪陈砚", {"thread": "苏鸢的判决", "status": "封存"}],
    "new_elements": [
        {"type": "character", "name": "黑市中间人", "description": "业债风险关联者"},
        {"type": "item", "name": "只读灵根日志", "description": "游离于灵网审计之外"},
        "旁路补丁",
    ],
}


def test_real_run_shapes_are_mapped():
    summary, dropped = coerce_chapter_summary(REAL_RUN_SUMMARY, "CH_001")
    assert summary.title == "断供倒计时" and summary.summary_200.startswith("陈砚")
    seeds = {(s.id, s.new_status, s.note) for s in summary.state_changes.seed_deltas}
    assert seeds == {("SED_005", "", "首次出现异常日志，尚未解读来源"), ("SED_001", "foreshadowed", "")}
    (loc,) = summary.state_changes.location_deltas
    assert (loc.id, loc.status) == ("霓渊-下环", "执法堂缉拿定位")
    assert summary.state_changes.character_deltas[0].stress_level == "8"
    assert summary.new_elements == ["黑市中间人 (character): 业债风险关联者",
                                    "只读灵根日志 (item): 游离于灵网审计之外", "旁路补丁"]
    assert summary.unresolved_threads == ["谁在追踪陈砚", "苏鸢的判决: 封存"]
    assert dropped == ["seed_deltas[2]: ValueError"]  # only the id-less item is lost


def test_well_formed_summary_round_trips():
    data = {"chapter_id": "CH_002", "title": "T", "summary_200": "S",
            "state_changes": {"seed_deltas": [{"id": "SED_1", "old_status": "planted", "new_status": "confirmed"}]},
            "new_elements": ["x"]}
    summary, dropped = coerce_chapter_summary(data, "CH_002")
    assert dropped == []
    assert summary.state_changes.seed_deltas[0].model_dump() == {
        "id": "SED_1", "old_status": "planted", "new_status": "confirmed", "note": ""}


def test_template_title_is_ignored_and_junk_tolerated():
    summary, dropped = coerce_chapter_summary(
        {"title": "<the title, without the chapter number>", "key_events": "not a list", "state_changes": ["bad"], "new_elements": None}, "CH_009")
    assert (summary.chapter_id, summary.title, summary.key_events) == ("CH_009", "", [])
    assert dropped == []


def test_n7_keeps_summary_despite_malformed_items(pg_pool, caplog):
    from tests._pg_helpers import create_project

    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    prose = "# 第一章 断供倒计时\n\n正文。\n[SUMMARY_JSON]\n" + json.dumps(REAL_RUN_SUMMARY, ensure_ascii=False)
    n7 = make_n7_editor(lambda p: prose, l2, L1Buffer("p1"), L3Builder("p1"))
    with caplog.at_level(logging.WARNING):
        out = n7(ChapterState(project_id="p1", chapter_seq=1))
    assert out["n7_prose"] == "# 第一章 断供倒计时\n\n正文。"
    assert out["chapter_summary"].summary_200.startswith("陈砚")
    assert any("dropped 1 malformed item" in r.getMessage() for r in caplog.records)


def test_chapter_title_resolution_order():
    beat = BeatSheet(chapter_id="CH_001", structural_role="setup")
    summary, _ = coerce_chapter_summary({"title": "断供倒计时"}, "CH_001")
    prose = "# 第一章 断供倒计时\n\n正文"
    assert _resolve_chapter_title(beat.model_copy(update={"chapter_title": "计划标题"}), summary, prose, 1) == "计划标题"
    assert _resolve_chapter_title(beat, summary, prose, 1) == "断供倒计时"
    assert _resolve_chapter_title(beat, None, prose, 1) == "第一章 断供倒计时"
    assert _resolve_chapter_title(None, None, "没有标题的正文", 7) == "Chapter 7"


def test_commit_uses_summary_title_and_keeps_model_summary(pg_pool):
    from unittest.mock import patch
    from ai_novel.db.chapter_repo import ChapterRepository
    from ai_novel.orchestrator.app import NovelOrchestrator

    init = ['{"genre": "g", "title_candidates": ["T"], "logline": "L"}', '{"setting": "S"}',
            '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
            '{"protagonist": {"name": "P"}}']
    responses = list(init)
    orch = NovelOrchestrator(lambda p: responses.pop(0) if responses else "{}")
    pid = orch.init_project("title novel")
    orch.confirm_project(pid)
    summary, _ = coerce_chapter_summary(REAL_RUN_SUMMARY, "CH_001")
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit(pid, {"chapter_seq": 1,
                                "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
                                "n7_prose": "# 第一章 断供倒计时\n\n正文。", "chapter_summary": summary})
    chapter = ChapterRepository().get(pid, 1)
    assert chapter is not None and chapter.title == "断供倒计时"
    entries = L1Buffer(pid).get_chapter_summaries()
    assert entries[-1]["summary_200"].startswith("陈砚")  # the model's summary, not joined beats
