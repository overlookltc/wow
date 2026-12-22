"""Stage 6 P1 boundary regressions (PG-backed): NaN/Inf gates, frontmatter newline sanitization, AMS, maintenance isolation."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai_novel.db.chapter_repo import ChapterRepository, export_project_chapters
from ai_novel.factory import chapter_factory, quality_gate
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import (
    NovelOrchestrator,
    _resolve_chapter_title,
    evaluate_attempt,
)
from ai_novel.orchestrator.init_phase import InitPhaseRunner
from ai_novel.utils import extract_json, parse_frontmatter
from tests._pg_helpers import create_project


class _ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


@pytest.mark.parametrize(
    "scores",
    [
        None,
        "not-a-dict",
        [8, 8],
        {"logic": "3"},
        {"logic": None},
        {"logic": True},
        {"logic": float("nan")},
        {"logic": float("inf")},
        {"logic": float("-inf")},
        {"logic": [3]},
    ],
)
def test_has_invalid_scores_rejects_invalid_containers_and_values(scores):
    assert quality_gate.has_invalid_scores({"overall_verdict": "Pass", "scores": scores}) is True


def test_quality_gate_missing_scores_contract_and_valid_numbers():
    assert quality_gate.has_invalid_scores(None) is True
    assert quality_gate.has_invalid_scores({"overall_verdict": "Pass"}) is False
    assert quality_gate.has_invalid_scores({"scores": {}}) is False
    assert quality_gate.has_invalid_scores({"scores": {"a": 7, "b": 6.5}}) is False
    assert chapter_factory._has_invalid_scores is quality_gate.has_invalid_scores


def test_low_scores_and_thresholds_treat_invalid_values_as_failures():
    report = {
        "scores": {
            "logic_consistency": float("nan"),
            "pacing": "3",
            "plot": 5,
        }
    }
    low = quality_gate.low_scores(report)
    assert len(low) == 3
    assert any("logic_consistency" in item for item in low)
    assert any("pacing" in item for item in low)
    assert "plot=5" in low
    assert quality_gate.low_score_count(report) == 3

    misses = quality_gate.scores_below_thresholds(
        report, {"logic_consistency_min": 7, "pacing_min": 6}
    )
    assert any("logic_consistency" in miss for miss in misses)
    assert any("pacing" in miss for miss in misses)


def test_evaluate_attempt_fails_closed_for_invalid_n8_and_n9_scores():
    base = {
        "n3_character_audit": {},
        "n7_prose": "正文",
        "n8_beta_report": {"verdict": "Pass", "scores": {"logic_consistency": 8}},
        "n9_critic_report": {
            "overall_verdict": "Pass",
            "scores": {"logic_consistency": "3", "pacing": None, "theme": float("nan")},
        },
        "fallbacks": {},
    }
    outcome = evaluate_attempt(base, thresholds={"logic_consistency_min": 7})
    assert outcome["passed"] is False
    assert outcome["reviewer"] == "N9" and outcome["kind"] == "quality"
    assert any("logic_consistency" in reason for reason in outcome["reasons"])

    non_dict_n9 = dict(base, n9_critic_report={"overall_verdict": "Pass", "scores": ["not", "a", "dict"]})
    outcome_non_dict = evaluate_attempt(non_dict_n9, thresholds={"logic_consistency_min": 7})
    assert outcome_non_dict["passed"] is False and outcome_non_dict["reviewer"] == "N9"

    nan_n8 = dict(
        base,
        n8_beta_report={"verdict": "Pass", "scores": {"logic_consistency": float("nan")}},
        n9_critic_report={"overall_verdict": "Pass", "scores": {"theme": 8}},
    )
    outcome_n8 = evaluate_attempt(nan_n8, thresholds={"logic_consistency_min": 7})
    assert outcome_n8["passed"] is False and outcome_n8["reviewer"] == "N8"
    assert any("logic_consistency" in reason for reason in outcome_n8["reasons"])


def test_chapter_factory_routes_invalid_n9_scores_away_from_n10(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    llm = _ScriptedLLM([
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "state_deltas": {}}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        "The chapter text.",
        '{"verdict": "Pass", "scores": {"logic_consistency": 8}}',
        '{"overall_verdict": "Pass", "scores": {"logic_consistency": "3"}}',
        '{"cover_image_prompt": "x"}',
    ])
    graph = build_chapter_factory(llm, l2, L1Buffer("p1"), L3Builder("p1"))
    result = graph.invoke(
        ChapterState(project_id="p1", chapter_seq=1),
        config={"configurable": {"thread_id": "stage6-n9-invalid"}},
    )
    assert result["n9_critic_report"]["overall_verdict"] == "Pass"
    assert result["n10_cover_output"] == {}
    assert llm.calls == 7
    outcome = evaluate_attempt(result)
    assert outcome["passed"] is False and outcome["reviewer"] == "N9"


def test_extract_json_rejects_non_finite_constants_without_raising():
    assert extract_json('{"verdict": "Pass", "scores": {"logic_consistency": NaN}}') is None
    assert extract_json('{"a": Infinity}') is None
    assert extract_json('{"a": -Infinity}') is None
    assert extract_json("[NaN]") is None
    assert extract_json('bad {"a": NaN} then {"ok": 1}') == {"ok": 1}
    assert extract_json('{"note": "NaN"}') == {"note": "NaN"}
    assert extract_json('```json\n{"a": NaN}\n```\n{"ok": true}') == {"ok": True}


def test_resolve_chapter_title_folds_newlines_and_falls_back():
    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="SETUP",
        chapter_title="第一章\r\n---\n恶意正文",
    )
    summary = SimpleNamespace(title="摘要\n标题")
    title = _resolve_chapter_title(beat, summary, "# 正文标题\n内容", 1)
    assert title == "第一章 --- 恶意正文"
    assert "\n" not in title and "\r" not in title

    blank_beat = BeatSheet(chapter_id="CH_001", structural_role="SETUP", chapter_title=" \r\n ")
    assert _resolve_chapter_title(blank_beat, summary, "", 2) == "摘要 标题"
    blank_summary = SimpleNamespace(title="\n")
    assert _resolve_chapter_title(blank_beat, blank_summary, "# 正文标题\n内容", 3) == "正文标题"
    assert _resolve_chapter_title(blank_beat, blank_summary, "没有标题的正文", 7) == "Chapter 7"


def test_commit_sanitized_title_preserves_complete_frontmatter(pg_pool, tmp_path):
    create_project("p1")
    L2Store("p1").init_defaults("p1")
    orch = NovelOrchestrator(llm=None)
    beat = BeatSheet(
        chapter_id="CH_001",
        chapter_title="第一章\n---\n恶意正文",
        structural_role="SETUP",
        state_deltas={},
    )
    prose = "安全正文第一段。\n安全正文第二段。"
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit("p1", {
            "chapter_seq": 1,
            "n5_beat_sheet": beat,
            "n7_prose": prose,
            "n3_character_audit": {"character_states": {}},
        })

    exported = export_project_chapters("p1", tmp_path / "out")
    md = exported[0].read_text(encoding="utf-8")
    meta, body = parse_frontmatter(md)
    assert meta["chapter_id"] == "CH_001"
    assert meta["title"] == "第一章 --- 恶意正文"
    assert meta["word_count"] == str(len(prose.split()))
    assert meta["published_at"]
    assert meta["status"] == "published"
    assert body == prose.strip()
    assert "word_count:" not in body and "published_at:" not in body


def test_init_defaults_includes_tension_architecture_and_all_modules_readable(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    modules = l2.list_modules()
    assert "Tension_Architecture" in modules
    for module in modules:
        assert l2.read(module) is not None
    tension = l2.read("Tension_Architecture")
    assert tension.module_name == "Tension_Architecture"
    assert tension.payload == {}


def test_init_phase_writes_valid_ams_tension_architecture(pg_pool):
    responses = [
        '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
        '{"setting": "S"}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
        '{"protagonist": {"name": "P"}, "supporting": []}',
    ]
    orch = NovelOrchestrator(_ScriptedLLM(responses))
    pid = orch.init_project("init tension")
    l2 = L2Store(pid)
    for module in l2.list_modules():
        assert l2.read(module) is not None
    tension = l2.read("Tension_Architecture")
    assert tension.payload["volume_curves"] == []
    assert tension.payload["current_curve"]["volume"] == 1
    assert tension.payload["current_curve"]["chapter_in_volume"] == 0


@pytest.mark.parametrize(
    "raw_json",
    [
        "[]",
        '{"current_curve": []}',
        '{"current_curve": "bad"}',
        '{"volume_curves": {}}',
    ],
)
def test_tension_tracker_load_rejects_invalid_root_and_shapes(pg_pool, raw_json):
    create_project("p_ten")
    with pg_pool.transaction() as conn:
        conn.execute(
            """
            INSERT INTO l2_documents (project_id, module_name, agent_id, module_type, updated_by, payload)
            VALUES ('p_ten', 'Tension_Architecture', 'tension-tracker', 'L2_GLOBAL_STATE', 'test', %s::jsonb)
            ON CONFLICT (project_id, module_name) DO UPDATE SET payload = EXCLUDED.payload
            """,
            (raw_json,),
        )
    with pytest.raises(ValueError):
        TensionTracker("p_ten").load()
    with pytest.raises(ValueError):
        TensionTracker("p_ten").update(5.0, 1)


def test_daily_maintenance_isolates_failing_projects_and_keeps_explicit_errors(pg_pool, caplog):
    create_project("a_fail")
    create_project("z_good")
    svc = InteractService()
    choice = svc.create_plot_choice(
        "z_good",
        1,
        "CH_001",
        "选择？",
        "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
        deadline_days=-1,
    )

    orch = NovelOrchestrator(llm=None)
    orig = svc.store.list_plot_choices

    def flaky(project_id, *args, **kwargs):
        if project_id == "a_fail":
            raise RuntimeError("injected maintenance failure")
        return orig(project_id, *args, **kwargs)

    with patch("ai_novel.interact.store.InteractStore.list_plot_choices", side_effect=flaky), \
         caplog.at_level(logging.WARNING):
        orch._daily_maintenance()

    assert svc.get_plot_choice(choice.choice_id).status == "resolved"
    assert any("a_fail" in r.getMessage() and "maintenance" in r.getMessage() for r in caplog.records)

    with patch("ai_novel.interact.store.InteractStore.list_plot_choices", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            orch._daily_maintenance("a_fail")
