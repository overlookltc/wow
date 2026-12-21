"""Regression tests for handoff task package D (early exits, event IDs, titles)."""
from pathlib import Path
from unittest.mock import patch

from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.interact.service import InteractService
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.models import BeatSheet, ChapterState, ChapterSummary, KeyEvent
from ai_novel.orchestrator.app import NovelOrchestrator


class RecordingLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


N4 = '{"branch_type": "conservative"}'
N5 = '{"chapter_id": "CH_001", "structural_role": "setup", "state_deltas": {}}'
N3 = '{"consistency_score": 9}'
N6 = '{"scenes": []}'
N8_PASS = '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8}}'
N9_PASS = '{"overall_verdict": "Pass", "scores": {"theme": 8, "pacing": 8, "character": 8}}'
N10 = '{"cover_image_prompt": "x"}'


def _graph(tmp_path, llm, thresholds=None):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    if thresholds is not None:
        doc = l2.read("QA_Thresholds")
        doc.payload = thresholds
        l2.write(doc)
    return build_chapter_factory(llm, l2, L1Buffer(tmp_path), L3Builder(tmp_path))


def _run(graph):
    return graph.invoke(
        ChapterState(project_id="p1", chapter_seq=1),
        config={"configurable": {"thread_id": "t"}},
    )


def test_n8_pass_below_threshold_loops_back_to_n5(tmp_path):
    low_pass = '{"verdict": "Pass", "scores": {"logic_consistency": 6, "plot_progression": 8}}'
    llm = RecordingLLM([
        N4, N5, N3, N6, "draft 1", low_pass,
        N5, N3, N6, "draft 2", N8_PASS, N9_PASS, N10,
    ])
    graph = _graph(tmp_path, llm, thresholds={"logic_consistency_min": 7})
    result = _run(graph)

    assert result["n7_prose"] == "draft 2"
    assert result["revise_loop_count"] == 1
    assert any("logic_consistency=6" in note for note in result["revise_notes"])
    assert result["n10_cover_output"]["cover_image_prompt"] == "x"
    assert len(llm.prompts) == 13
    assert "logic_consistency=6" in llm.prompts[6]  # N5 spent the revision note


def test_n9_pass_with_three_low_dimensions_skips_n10(tmp_path):
    low_n9 = '{"overall_verdict": "Pass", "scores": {"a": 5, "b": 4, "c": 3, "d": 8}}'
    llm = RecordingLLM([N4, N5, N3, N6, "prose", N8_PASS, low_n9, N10])
    graph = _graph(tmp_path, llm)
    result = _run(graph)

    assert result["n9_critic_report"]["overall_verdict"] == "Pass"
    assert result["n10_cover_output"] == {}
    assert len(llm.prompts) == 7


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


def test_commit_stores_real_timeline_event_ids_in_pov_known_events(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("event ids")
    orch.confirm_project(pid)
    summary = ChapterSummary(
        chapter_id="CH_001",
        summary_200="摘要",
        key_events=[
            KeyEvent(event_type="battle", outcome="win"),
            KeyEvent(event_type="reveal", outcome="secret"),
        ],
    )
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit(pid, {
            "chapter_seq": 1,
            "chapter_summary": summary,
            "n7_prose": "正文。",
            "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        })

    pov = POVRegistry(tmp_path / pid).load()
    protag = next(pc for pc in pov["pov_characters"] if pc["char_id"] == "PROTAG")
    known = protag["knowledge_model"]["known_events"]
    assert known == ["EVT_001", "EVT_002"]
    assert not any(event.startswith("EVT_CH_") for event in known)


def test_auto_create_interactions_uses_resolved_chapter_title(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM())
    pid = orch.init_project("choice title")
    beat = BeatSheet(
        chapter_id="CH_002",
        chapter_title="第二章 风起",
        structural_role="development",
        has_plot_choice=True,
        plot_choice_hint="关键抉择",
    )
    state = ChapterState(project_id=pid, chapter_seq=2, n5_beat_sheet=beat)
    orch._auto_create_interactions(pid, 2, state)

    choices = InteractService(Path(tmp_path) / pid).list_plot_choices(pid)
    assert len(choices) == 1
    assert choices[0].chapter_title == "第二章 风起"
    assert choices[0].chapter_title != "CH_002"
