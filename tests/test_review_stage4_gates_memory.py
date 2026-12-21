"""Stage 4 regression suite: unified quality gates, LLM boundary parsing, memory engines."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.agents.nodes import make_n3_character, make_n5_plot, make_n8_beta, veto_reason
from ai_novel.factory import chapter_factory, quality_gate
from ai_novel.factory.chapter_factory import MAX_REVISE_LOOPS, build_chapter_factory
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.graph_validator import GraphValidator
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder, _CHUNK_MAX_CHARS
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.seed_manager import SeedManager
from ai_novel.memory.selector import L0Selector
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import (
    AMSDocument,
    BeatSheet,
    ChapterState,
    ChapterSummary,
    CharacterDelta,
    KeyEvent,
    SeedOperation,
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt
from ai_novel.orchestrator.init_phase import InitPhaseRunner
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler, find_free_slots
from ai_novel.orchestrator.scheduler import resolve_timezone
from ai_novel.orchestrator.scheduler_config import DEFAULT_CONFIG, DEFAULT_TIMEZONE, SchedulerConfig
from ai_novel.utils import extract_json, parse_frontmatter


class ScriptedLLM:
    def __init__(self, responses=None, default="{}"):
        self.responses = list(responses or [])
        self.default = default
        self.calls = 0
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else self.default

    invoke = __call__


def _stores(tmp_path: Path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    return l2, L1Buffer(tmp_path), L3Builder(tmp_path)


def _write_project(tmp_path: Path, project_id: str = "p1", current_chapter: int = 0) -> Path:
    project_dir = tmp_path / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project_id": project_id,
        "status": "serializing",
        "title": "Book",
        "genre": "fantasy",
        "synopsis": "test",
        "tags": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schedule": {
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        "progress": {"current_chapter": current_chapter, "total_published_words": 0},
        "quality_gate": {},
    }
    (project_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    L2Store(project_dir).init_defaults(project_id)
    return project_dir


def _chapter_result(**overrides):
    base = {
        "chapter_seq": 1,
        "n4_narrative_decision": {},
        "n5_beat_sheet": BeatSheet(
            chapter_id="CH_001",
            chapter_title="测试章",
            structural_role="SETUP",
            key_beats=["主角醒来"],
            state_deltas={},
        ),
        "n3_character_audit": {"character_states": {}},
        "n7_prose": "# 第一章 测试章\n\n正文内容足够好。",
        "chapter_summary": None,
        "n9_critic_report": {"overall_verdict": "Pass", "golden_lines": []},
        "n10_cover_output": {},
        "fallbacks": {},
    }
    base.update(overrides)
    return base


# ── 1. Unified quality gates + N8 routing ───────────────────────────────────


def test_n8_pass_below_threshold_budget_exhaustion_ends_without_n9_n10(tmp_path):
    l2, l1, l3 = _stores(tmp_path)
    doc = l2.read("QA_Thresholds")
    doc.payload = {"logic_consistency_min": 7}
    l2.write(doc)

    n4 = '{"branch_type": "conservative"}'
    n5 = '{"chapter_id": "CH_001", "structural_role": "setup", "state_deltas": {}}'
    n3 = '{"consistency_score": 9}'
    n6 = '{"scenes": []}'
    prose = "一章正文。"
    n8_low_pass = '{"verdict": "Pass", "scores": {"logic_consistency": 4}}'
    unit = [n5, n3, n6, prose, n8_low_pass]
    llm = ScriptedLLM([n4, *unit, *unit, *unit, '{"overall_verdict": "Pass"}', '{"cover_image_prompt": "x"}'])

    graph = build_chapter_factory(llm, l2, l1, l3)
    result = graph.invoke(
        ChapterState(project_id="p1", chapter_seq=1),
        config={"configurable": {"thread_id": "stage4-budget"}},
    )

    assert result["revise_loop_count"] == MAX_REVISE_LOOPS + 1
    assert result["n9_critic_report"] == {}
    assert result["n10_cover_output"] == {}
    assert llm.calls == 1 + 5 * (MAX_REVISE_LOOPS + 1)
    outcome = evaluate_attempt(result, thresholds={"logic_consistency_min": 7})
    assert outcome["passed"] is False and outcome["reviewer"] == "N8"


@pytest.mark.parametrize(
    "n8_report",
    [
        {"verdict": "Pass"},
        {"verdict": "Pass", "scores": {}},
        {"verdict": "Pass", "scores": {"logic_consistency": "2"}},
        {"verdict": "Pass", "scores": {"logic_consistency": None}},
        {"verdict": "Pass", "scores": {"logic_consistency": True}},
        {"verdict": "Pass", "scores": {"logic_consistency": [2]}},
    ],
)
def test_threshold_gate_fails_closed_for_missing_or_invalid_scores(n8_report):
    result = {
        "n3_character_audit": {"veto_power_exercised": False, "vetoed_beats": []},
        "n7_prose": "正文内容",
        "n8_beta_report": n8_report,
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {}},
        "fallbacks": {},
    }
    outcome = evaluate_attempt(result, thresholds={"logic_consistency_min": 7})
    assert outcome["passed"] is False
    assert outcome["reviewer"] == "N8"


def test_quality_gate_helpers_tolerate_non_dict_scores_without_attribute_error():
    bad = {"verdict": "Pass", "scores": [8, 8, 8]}
    result = {
        "n3_character_audit": {},
        "n7_prose": "正文",
        "n8_beta_report": bad,
        "n9_critic_report": {"overall_verdict": "Pass", "scores": "not-a-dict"},
        "fallbacks": {},
    }
    outcome = evaluate_attempt(result, thresholds={"logic_consistency_min": 7})
    assert outcome["passed"] is False
    assert quality_gate.scores_below_thresholds(bad, {"logic_consistency_min": 7})
    assert isinstance(quality_gate.low_scores(bad), list)
    assert quality_gate.low_score_count(bad) >= 0
    assert chapter_factory._scores_below_thresholds is quality_gate.scores_below_thresholds
    assert chapter_factory._low_score_count is quality_gate.low_score_count


def test_run_review_fails_closed_on_non_dict_scores_without_crashing(tmp_path):
    l2, l1, l3 = _stores(tmp_path)
    llm = ScriptedLLM(['{"verdict": "Pass", "scores": [8, 8]}'] * 2)
    node = make_n8_beta(llm, l2, l1, l3)
    out = node(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
    report = out["n8_beta_report"]
    assert report["verdict"] == "Revise"
    assert report["review_unavailable"] is True


# ── 2. init_project cleanup + init_phase null safety ────────────────────────

INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


def test_init_project_backfills_manifest_with_null_and_non_list_fields(tmp_path):
    responses = [
        json.dumps({
            "genre": None,
            "title_candidates": [None, 123, "Real Title"],
            "logline": None,
            "tropes": None,
        }),
        '{"setting": "S"}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
        '{"protagonist": {"name": "P"}, "supporting": []}',
    ]
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(responses))
    pid = orch.init_project("null backfill")
    manifest = json.loads((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["genre"] == "pending_proposal"
    assert manifest["title"] == "Real Title"
    assert manifest["tags"] == []
    assert manifest["synopsis"] == ""


def test_init_project_cleans_directory_when_manifest_write_fails(tmp_path):
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(INIT))
    with patch.object(NovelOrchestrator, "_write_manifest", side_effect=RuntimeError("disk")):
        with pytest.raises(RuntimeError):
            orch.init_project("write fail")
    assert not (tmp_path / "write_fail").exists()


def test_init_project_cleans_directory_on_keyboard_interrupt(tmp_path):
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(INIT))
    with patch.object(InitPhaseRunner, "run", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            orch.init_project("interrupt init")
    assert not (tmp_path / "interrupt_init").exists()


def test_init_phase_replaces_explicit_nulls_with_type_defaults(tmp_path):
    project_dir = tmp_path / "null_init"
    project_dir.mkdir()
    responses = [
        json.dumps({
            "genre": "fantasy",
            "tone": None,
            "title_candidates": ["B"],
            "tropes": None,
        }),
        json.dumps({
            "setting": None,
            "eras": None,
            "factions": None,
            "core_mechanism": None,
            "spatial_topology": "bad",
            "dynamic_ecology": [],
            "threats": None,
            "active_locations": None,
        }),
        json.dumps({
            "themes": None,
            "seeds": None,
            "volume_structure": None,
            "seed_pool": None,
        }),
        json.dumps({
            "protagonist": {"name": "Hero"},
            "supporting": None,
            "relationship_web": None,
        }),
    ]
    runner = InitPhaseRunner(project_dir, ScriptedLLM(responses))
    runner.run("test")
    world = runner.l2.read_payload("World_Codex")
    story = runner.l2.read_payload("Story_Graph")
    psycho = runner.l2.read_payload("Psycho_Matrix")
    assert world["setting"] == ""
    assert world["eras"] == []
    assert world["factions"] == []
    assert world["core_mechanism"] == {}
    assert world["spatial_topology"] == {}
    assert world["dynamic_ecology"] == {}
    assert world["threats"] == []
    assert world["active_locations"] == []
    assert story["themes"] == []
    assert isinstance(story["seed_pool"], dict)
    assert story["seed_pool"]["seeds"] == []
    assert story["seed_pool"]["sub_lines"] == []
    assert story["seed_pool"]["convergence_protocol"]["per_volume_gates"] == []
    assert psycho["supporting"] == []
    assert psycho["relationship_web"] == ""


# ── 3. Memory engines ───────────────────────────────────────────────────────


def test_reversed_duplicate_edge_swaps_inherited_sentiment():
    cg = CharacterGraph({
        "nodes": [
            {"char_id": "PROTAG", "name": "林风"},
            {"char_id": "CHAR_A", "name": "苏瑶"},
        ],
        "edges": [
            {
                "edge_id": "EDGE_001",
                "from_id": "PROTAG",
                "to_id": "CHAR_A",
                "sentiment": {"from_perspective": 0.9, "to_perspective": -0.8},
            },
            {
                "edge_id": "EDGE_002",
                "from_id": "CHAR_A",
                "to_id": "PROTAG",
            },
        ],
    })
    assert len(cg.edges) == 1
    edge = cg.edges[0]
    assert (edge.from_id, edge.to_id) == ("CHAR_A", "PROTAG")
    assert edge.sentiment == {"from_perspective": -0.8, "to_perspective": 0.9}


@pytest.mark.parametrize("exit_method", ["mark_deceased", "retire_character"])
def test_inactive_characters_are_never_dormant_or_stagnant(exit_method):
    cg = CharacterGraph()
    cg.get_or_create_node("PROTAG", name="主角", char_type="protagonist", tier="S")
    cg.get_or_create_node("CHAR_A", name="师父", char_type="supporting", tier="A")
    for ch in range(1, 31):
        cg.add_appearance("PROTAG", f"CH_{ch:03d}")
    getattr(cg, exit_method)("CHAR_A", "离场", "CH_030")
    node = cg.get_node("CHAR_A")
    assert node.lifecycle.dormancy_warning is False
    cg.update_metrics()
    assert cg.global_metrics["dormant_count"] == 0
    assert "CHAR_A" not in [a["char_id"] for a in cg.get_characters_needing_attention()]
    assert "CHAR_A" not in [s["char_id"] for s in GraphValidator(cg).check_arc_stagnation()]


def test_tension_reject_sets_on_track_false_and_persists(tmp_path):
    tracker = TensionTracker(tmp_path)
    tracker.update(9.0, 1, volume=1)
    tracker.update(9.0, 2, volume=1)
    third = tracker.update(9.0, 3, volume=1)
    assert third["verdict"] == "FORCE_BREATHE"
    fourth = tracker.update(8.0, 4, volume=1)
    assert fourth["verdict"] == "REJECT"
    assert fourth["curve"]["on_track"] is False
    assert tracker.load()["current_curve"]["on_track"] is False


def test_seed_manager_rejects_status_regression_and_resets_on_same_status_touch():
    sm = SeedManager()
    sm.plant_seed("SED_001", "主线", seed_type="main", priority="A", chapter="CH_001")
    sm.apply_operation(SeedOperation(seed_id="SED_001", new_status="resolved", reason="done", chapter="CH_003"))
    assert sm.apply_operation(SeedOperation(seed_id="SED_001", new_status="planted", reason="oops", chapter="CH_004")) is False
    assert sm.apply_operation(SeedOperation(seed_id="SED_001", new_status="advanced", reason="oops", chapter="CH_004")) is False
    seed = sm.get_seed("SED_001")
    assert seed.status == "resolved"
    assert seed.resolution_chapter == "CH_003"

    sm.plant_seed("SED_002", "另一条", seed_type="main", chapter="CH_001")
    for _ in range(5):
        sm.increment_dormancy(exclude_ids={"SED_001"})
    seed2 = sm.get_seed("SED_002")
    assert seed2.dormancy_counter == 5 and seed2.recovery is not None
    assert sm.apply_operation(SeedOperation(seed_id="SED_002", new_status="planted", reason="hint", chapter="CH_006")) is True
    assert seed2.dormancy_counter == 0
    assert seed2.recovery is None
    assert sm.apply_operation(SeedOperation(seed_id="SED_002", new_status="planted", chapter="CH_007")) is True


def test_seed_operations_normalize_null_reason_and_skip_non_dict_entries():
    sm = SeedManager()
    sm.plant_seed("SED_001", "种子", chapter="CH_001")
    count = sm.apply_operations([
        "not-a-dict",
        None,
        123,
        {"seed_id": "SED_001", "new_status": "advanced", "reason": None},
    ], "CH_002")
    assert count == 1
    seed = sm.get_seed("SED_001")
    assert seed.status == "advanced"
    assert seed.status_history[-1]["event"] == ""


def test_timeline_get_events_since_uses_chapter_number_without_fallback(tmp_path):
    timeline = TimelineEngine(tmp_path)
    timeline.add_event(chapter="CH_001", event_type="battle", description="一")
    timeline.add_event(chapter="CH_002", event_type="reveal", description="二")
    assert timeline.get_events_since("CH_003") == []
    assert [e["chapter"] for e in timeline.get_events_since("CH_001")] == ["CH_002"]
    assert timeline.get_events_since("CH_002") == []


def test_l1_buffer_non_positive_limits_and_malformed_summary_ids(tmp_path):
    buf = L1Buffer(tmp_path)
    buf.append_beat_sheet("CH_001", {"chapter_id": "CH_001"}, {})
    buf.append_beat_sheet("CH_002", {"chapter_id": "CH_002"}, {})
    buf.append_event("E1")
    buf.append_event("E2")
    buf.append_prose("CH_001", "p1")
    buf.append_prose("CH_002", "p2")
    assert buf.get_recent_beat_sheets(limit=0) == []
    assert buf.get_recent_events(limit=0) == []
    assert buf.get_recent_prose(limit=0) == []
    assert buf.get_recent_beat_sheets(limit=-1) == []

    buf.append_chapter_summary(ChapterSummary(chapter_id="CH_001", title="一", summary_200="摘要"))
    data = buf._load(buf._summaries_path)
    data["entries"].extend([
        {"chapter_id": None},
        {"chapter_id": "bad-id"},
        {"chapter_id": 123},
        "not-a-dict",
        {"chapter_id": "CH_002", "title": "二"},
    ])
    buf._save(buf._summaries_path, data)
    subset = buf.get_chapter_summaries(chapter_range=(1, 2))
    assert {e["chapter_id"] for e in subset if isinstance(e, dict)} == {"CH_001", "CH_002"}


def test_l0_selector_expands_character_id_and_name_aliases(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    cg = CharacterGraph()
    cg.get_or_create_node("PROTAG", name="林风", char_type="protagonist", tier="S")
    doc = l2.read("Character_Graph")
    doc.payload = cg.to_payload()
    l2.write(doc)

    l1 = L1Buffer(tmp_path)
    l1.append_chapter_summary(ChapterSummary(
        chapter_id="CH_001",
        title="初战",
        summary_200="林风在古镇击败黑衣人。",
        key_events=[KeyEvent(
            event_type="battle",
            characters_involved=["林风"],
            location="古镇",
            outcome="林风击败黑衣人",
        )],
    ))
    l3 = L3Builder(tmp_path)
    l3.index_chapter("CH_001", "")
    selector = L0Selector(l2, L1Compressor(tmp_path), l3)

    by_id = selector.get_working_set("plot-architect", {"beat_sheet": {"character_assets_used": ["PROTAG"]}})
    id_events = [h for h in by_id["l3_injections"] if h.get("partition") == "events"]
    assert len(id_events) == 1

    by_name = selector.get_working_set("plot-architect", {"beat_sheet": {"character_assets_used": ["林风"]}})
    name_events = [h for h in by_name["l3_injections"] if h.get("partition") == "events"]
    assert len(name_events) == 1


# ── 4. LLM boundary parsing + serialization ─────────────────────────────────


def test_assemble_context_serializes_datetime_and_formats_dict_factions(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    doc = l2.read("World_Codex")
    doc.payload = {
        "setting": "雾城",
        "factions": [{"name": "Iron Guild", "goal": "rule"}, {"label": "Mage Circle"}],
    }
    l2.write(doc)
    genre_doc = l2.read("Genre_Engine")
    genre_doc.payload = {"genre": "悬疑", "tropes": [{"name": "密室"}, "孤岛"]}
    l2.write(genre_doc)

    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="SETUP",
        published_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )
    ctx = assemble_context(
        "plot-architect", l2, None, None,
        task_input={"beat_sheet": beat.model_dump(), "chapter_seq": 1},
        system_instruction="sys",
    )
    assert "2026-01-02" in ctx
    assert "Iron Guild" in ctx and "Mage Circle" in ctx
    assert "密室" in ctx and "孤岛" in ctx

    doc = l2.read("World_Codex")
    doc.payload = {"setting": "雾城", "factions": "Iron Guild"}
    l2.write(doc)
    ctx2 = assemble_context("plot-architect", l2, None, None, {"chapter_seq": 1}, "sys")
    assert "Iron Guild" in ctx2 and "I; r; o; n" not in ctx2


def test_beatsheet_plot_choice_none_and_supporting_count_zero():
    beat = BeatSheet(chapter_id="CH_001", structural_role="SETUP", plot_choice=None)  # type: ignore[arg-type]
    assert beat.plot_choice == {}
    from ai_novel.models import EnhancedDirection
    base = {"direction": "story"}
    assert EnhancedDirection(story_seed="story").to_enriched_task_input("character-psychologist-init") == base
    with_zero = EnhancedDirection(story_seed="story", supporting_count=0).to_enriched_task_input(
        "character-psychologist-init"
    )
    assert with_zero.get("supporting_count") == "0"


def test_derive_chapter_summary_tolerates_nulls_and_marks_sixth_beat_transformation():
    summary = derive_chapter_summary(
        {"key_beats": ["b1"], "structural_role": None},
        {"character_states": None, "new_characters_detected": None},
        "CH_001",
    )
    assert summary is not None
    assert summary.state_changes.character_deltas == []

    summary2 = derive_chapter_summary(
        {"key_beats": ["b1"], "structural_role": "SETUP"},
        {"character_states": {"主角": {"stress_level": 5, "moral_alignment_shift": "", "relationship_delta": None}}},
        "CH_001",
    )
    assert summary2 is not None
    assert summary2.state_changes.character_deltas[0].relationship_change == ""

    for beats in (["b1", "b2", "b3", "b4", "b5"], ["b1", "b2", "b3", "b4", "b5", "b6"]):
        summary3 = derive_chapter_summary(
            {"key_beats": beats, "structural_role": "CONFRONTATION"}, {}, "CH_001"
        )
        assert summary3 is not None
        assert len(summary3.key_events) == 5
        assert summary3.key_events[-1].event_type == "transformation"


def test_veto_reason_only_accepts_list_vetoed_beats():
    assert veto_reason({"veto_power_exercised": True, "vetoed_beats": 1})
    assert "未给出具体节拍" in veto_reason({"veto_power_exercised": True, "vetoed_beats": 1})
    reason = veto_reason({"veto_power_exercised": True, "vetoed_beats": "abc"})
    assert "未给出具体节拍" in reason


def test_final_commit_rejects_bool_chapter_seq(tmp_path):
    project_dir = _write_project(tmp_path, "bool_seq")
    orch = NovelOrchestrator(tmp_path, ScriptedLLM())
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        with pytest.raises(ValueError):
            orch.final_commit("bool_seq", _chapter_result(chapter_seq=True))
    assert not (project_dir / "chapters" / "CH_001.md").exists()


@pytest.mark.parametrize("golden_lines", [None, "金句"])
def test_final_commit_survives_null_and_string_optional_llm_fields(tmp_path, golden_lines):
    project_dir = _write_project(tmp_path, "malformed_optional")
    orch = NovelOrchestrator(tmp_path, ScriptedLLM())
    result = _chapter_result(
        n4_narrative_decision={
            "seeds_to_plant": None,
            "seeds_to_resolve": "不该拆字",
            "seed_operations": [None, "bad", {"seed_id": "SED_001", "new_status": "advanced", "reason": None}],
            "pov_decision": {"selected_pov": "PROTAG"},
        },
        n5_beat_sheet=BeatSheet(
            chapter_id="CH_001",
            chapter_title="测试章",
            structural_role="SETUP",
            key_beats=["b1"],
            state_deltas={"actors": ["not-a-map"], "locations": "not-a-map"},
        ),
        n3_character_audit={"character_states": None},
        n9_critic_report={"overall_verdict": "Pass", "golden_lines": golden_lines},
        n10_cover_output={"visual_style_dna": None},
    )
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit("malformed_optional", result)

    assert (project_dir / "chapters" / "CH_001.md").exists()
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["progress"]["current_chapter"] == 1
    thematic = L2Store(project_dir).read_payload("Thematic_Anchor")
    assert thematic.get("golden_lines_archive", []) == []
    story = L2Store(project_dir).read_payload("Story_Graph")
    assert story["seed_pool"]["seeds"] == []


def test_is_template_regurgitation_is_type_safe_and_detects_angle_placeholders():
    assert BeatSheet.is_template_regurgitation({"chapter_id": 1, "structural_role": "SETUP"}) is False
    assert BeatSheet.is_template_regurgitation({
        "chapter_id": "CH_001", "structural_role": "SETUP", "atomic_beats": {"a": 1}
    }) is False
    assert BeatSheet.is_template_regurgitation({
        "chapter_id": "<CH_001>", "structural_role": "SETUP"
    }) is True
    verbatim = {
        "chapter_id": "<CH_001>",
        "structural_role": "<SETUP | CONFRONTATION | RESOLUTION | CLIFFHANGER>",
        "atomic_beats": [{
            "beat_id": "<B1>",
            "action": "<具体动作描述>",
            "function": "<推进/揭示/冲突>",
            "component": "<对应上述5要素之一>",
            "temporal_layer": 0,
        }],
    }
    assert BeatSheet.is_template_regurgitation(verbatim) is True
    assert BeatSheet.is_template_regurgitation({
        "chapter_id": "CH_001",
        "structural_role": "SETUP",
        "atomic_beats": [{"beat_id": "B1", "action": "推门", "function": "推进"}],
    }) is False


def test_n5_template_check_failure_is_contained_as_invalid_beat_sheet(tmp_path):
    l2, l1, l3 = _stores(tmp_path)
    with patch.object(BeatSheet, "is_template_regurgitation", side_effect=RuntimeError("boom")):
        out = make_n5_plot(
            ScriptedLLM(['{"chapter_id": "CH_001", "structural_role": "setup"}']),
            l2, l1, l3,
        )(ChapterState(project_id="p1", chapter_seq=1))
    assert out["fallbacks"] == {"N5": "invalid beat sheet"}


def test_utils_extract_json_handles_four_interference_patterns():
    assert extract_json('Here is {PROTAG} plan:\n{"a": 1}') == {"a": 1}
    assert extract_json('{"a": 1}\nSee {note}') == {"a": 1}
    assert extract_json('```markdown\nhello\n```\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('{"a": 1}\n{"b": 2}') == {"a": 1}
    from ai_novel.cli_wizard import _extract_json
    assert _extract_json('Here is {PROTAG} plan:\n{"a": 1}') == {"a": 1}


def test_parse_frontmatter_line_anchored_handles_dashes_in_title():
    md = "---\nchapter_id: CH_001\ntitle: 第一幕---终章\nstatus: published\n---\n\n正文内容"
    meta, body = parse_frontmatter(md)
    assert meta["title"] == "第一幕---终章"
    assert meta["status"] == "published"
    assert body == "正文内容"
    assert parse_frontmatter("正文---非frontmatter") == ({}, "正文---非frontmatter")


def test_l3_chunk_text_single_newlines_and_overlong_paragraphs_stay_bounded():
    prose = "\n".join(
        f"第{i:02d}段：夜雨倾盆而下，林风握紧手中长剑站在城墙边缘凝视着远方逐渐逼近的黑影与火光。" * 2
        for i in range(1, 31)
    )
    chunks = L3Builder._chunk_text(prose)
    assert len(chunks) > 1
    assert all(len(c) <= _CHUNK_MAX_CHARS for c in chunks)

    long_para = "没有标点的超长段落" * 200
    long_chunks = L3Builder._chunk_text(long_para)
    assert len(long_chunks) > 1
    assert all(len(c) <= _CHUNK_MAX_CHARS for c in long_chunks)
    assert "".join(long_chunks) == long_para

    punctuated = "这是一句话。" * 200
    punct_chunks = L3Builder._chunk_text(punctuated)
    assert all(len(c) <= _CHUNK_MAX_CHARS for c in punct_chunks)
    assert all(c.endswith("。") for c in punct_chunks)


# ── 5. Scheduler + N4 POV/flashback boundary ────────────────────────────────


def test_scheduler_config_validates_null_non_numeric_list_and_resolve_timezone(tmp_path):
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps({
            "cooldown_minutes": None,
            "timezone": 123,
            "lock_timeout_minutes": "bad",
            "default_window_hours": [],
        }),
        encoding="utf-8",
    )
    cfg = SchedulerConfig.load(tmp_path)
    assert cfg.cooldown_minutes == DEFAULT_CONFIG["cooldown_minutes"]
    assert cfg.timezone == DEFAULT_CONFIG["timezone"]
    assert cfg.lock_timeout_seconds == DEFAULT_CONFIG["lock_timeout_minutes"] * 60.0
    assert cfg.default_window_hours == DEFAULT_CONFIG["default_window_hours"]

    (tmp_path / "scheduler_config.json").write_text("[1, 2, 3]", encoding="utf-8")
    cfg2 = SchedulerConfig.load(tmp_path)
    assert cfg2.timezone == DEFAULT_TIMEZONE

    assert resolve_timezone(123).key == DEFAULT_TIMEZONE  # type: ignore[arg-type]


def test_find_free_slots_non_positive_window_hours_returns_empty(tmp_path):
    assert find_free_slots([], window_hours=0) == []
    assert find_free_slots([], window_hours=-2) == []
    sched = TimeSlottedScheduler(tmp_path)
    assert sched.suggest_alternatives(window_hours=0) == []


def test_n3_flashback_enabled_top_level_injects_snapshot_without_annotation_enabled(tmp_path):
    l2, l1, l3 = _stores(tmp_path)
    tl = TimelineEngine(tmp_path)
    tl.store_snapshot("CH_000", "past", {"PROTAG": {"stress_level": 1}}, {}, [])
    llm = ScriptedLLM(['{"consistency_score": 8, "character_states": {}}'])
    n3 = make_n3_character(llm, l2, l1, l3)
    state = ChapterState(
        project_id="p1",
        chapter_seq=1,
        n4_narrative_decision={
            "pov_decision": {
                "selected_pov": "PROTAG",
                "flashback_enabled": True,
                "flashback_annotation": {
                    "enabled": False,
                    "target_chapter": "CH_000",
                    "story_time": "十年前",
                    "pov_character": "PROTAG",
                    "trigger": "旧照片",
                },
            }
        },
    )
    n3(state)
    prompt = llm.prompts[0]
    task = json.loads(prompt.split("<current_task>", 1)[1].split("</current_task>", 1)[0].strip())
    assert task["flashback_target"] == "CH_000"
    assert task["snapshot_data"]["characters"]["PROTAG"]["stress_level"] == 1


def test_commit_records_pov_distance_flashback_alias_registration_and_snapshot_fields(tmp_path):
    project_dir = _write_project(tmp_path, "pov_commit")
    orch = NovelOrchestrator(tmp_path, ScriptedLLM())
    summary = ChapterSummary(
        chapter_id="CH_001",
        summary_200="摘要",
        key_events=[KeyEvent(event_type="battle", outcome="胜利")],
        state_changes=StateChanges(character_deltas=[
            CharacterDelta(
                id="CHAR_A",
                stress_level="7",
                moral_position="动摇",
                arc_stage_progress="觉醒",
                location_change="洛阳→长安",
            )
        ]),
    )
    result = _chapter_result(
        chapter_summary=summary,
        n4_narrative_decision={
            "pov_decision": {
                "selected_pov": "CHAR_A",
                "narrative_distance": "omniscient",
                "flashback_enabled": True,
                "flashback_annotation": {
                    "enabled": False,
                    "story_time": "十年前",
                    "pov_character": "CHAR_A",
                    "trigger": "旧照片",
                    "key_revelation": "身世",
                },
            }
        },
    )
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit("pov_commit", result)

    pov = POVRegistry(project_dir).load()
    assignment = pov["chapter_assignments"][-1]
    assert assignment["pov"] == "CHAR_A"
    assert assignment["distance"] == "omniscient"
    char_entry = next(pc for pc in pov["pov_characters"] if pc["char_id"] == "CHAR_A")
    assert char_entry["knowledge_model"]["known_events"] == ["EVT_001"]

    timeline = TimelineEngine(project_dir).load()
    assert len(timeline["flashback_registry"]) == 1
    snapshot = TimelineEngine(project_dir).get_snapshot("CH_001")
    assert snapshot is not None
    state = snapshot["characters"]["CHAR_A"]
    assert state["stress_level"] == "7"
    assert state["moral_position"] == "动摇"
    assert state["location"] == "长安"
