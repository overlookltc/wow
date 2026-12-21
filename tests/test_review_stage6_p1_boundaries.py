"""Stage 6 P1 boundary regressions (P1-1 ~ P1-5)."""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai_novel.factory import chapter_factory, quality_gate
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.interact import index as interact_index
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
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


class _ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


def _write_project(
    workspace: Path,
    project_id: str = "p1",
    *,
    status: str = "serializing",
    current_chapter: int = 0,
) -> Path:
    project_dir = workspace / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project_id": project_id,
        "status": status,
        "title": f"Title {project_id}",
        "genre": "fantasy",
        "synopsis": "test",
        "tags": [],
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        "schedule": {
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        "progress": {"current_chapter": current_chapter, "total_published_words": 0},
        "quality_gate": {},
    }
    (project_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    L2Store(project_dir).init_defaults(project_id)
    return project_dir


# ── P1-1: quality gate NaN / non-numeric fail-closed + extract_json constants ─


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
    report = {"overall_verdict": "Pass", "scores": scores}
    assert quality_gate.has_invalid_scores(report) is True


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
    assert outcome["reasons"]
    assert any("logic_consistency" in reason for reason in outcome["reasons"])

    non_dict_n9 = dict(
        base, n9_critic_report={"overall_verdict": "Pass", "scores": ["not", "a", "dict"]}
    )
    outcome_non_dict = evaluate_attempt(
        non_dict_n9, thresholds={"logic_consistency_min": 7}
    )
    assert outcome_non_dict["passed"] is False
    assert outcome_non_dict["reviewer"] == "N9"
    assert outcome_non_dict["reasons"]

    nan_n8 = dict(
        base,
        n8_beta_report={"verdict": "Pass", "scores": {"logic_consistency": float("nan")}},
        n9_critic_report={"overall_verdict": "Pass", "scores": {"theme": 8}},
    )
    outcome_n8 = evaluate_attempt(nan_n8, thresholds={"logic_consistency_min": 7})
    assert outcome_n8["passed"] is False
    assert outcome_n8["reviewer"] == "N8"
    assert any("logic_consistency" in reason for reason in outcome_n8["reasons"])


def test_chapter_factory_routes_invalid_n9_scores_away_from_n10(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    llm = _ScriptedLLM([
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "state_deltas": {}}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        "正文内容。",
        '{"verdict": "Pass", "scores": {"logic_consistency": 8}}',
        '{"overall_verdict": "Pass", "scores": {"logic_consistency": "3"}}',
        '{"cover_image_prompt": "x"}',
    ])
    graph = build_chapter_factory(llm, l2, L1Buffer(tmp_path), L3Builder(tmp_path))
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


# ── P1-2: chapter title newline / frontmatter injection ─────────────────────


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

    blank_beat = BeatSheet(
        chapter_id="CH_001", structural_role="SETUP", chapter_title=" \r\n "
    )
    assert _resolve_chapter_title(blank_beat, summary, "", 2) == "摘要 标题"
    blank_summary = SimpleNamespace(title="\n")
    assert _resolve_chapter_title(blank_beat, blank_summary, "# 正文标题\n内容", 3) == "正文标题"
    assert _resolve_chapter_title(blank_beat, blank_summary, "没有标题的正文", 7) == "第 7 章"


def test_commit_sanitized_title_preserves_complete_frontmatter(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    project_dir = _write_project(workspace, "p1")
    orch = NovelOrchestrator(workspace, llm=None)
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

    md = (project_dir / "chapters" / "CH_001.md").read_text(encoding="utf-8")
    meta, body = parse_frontmatter(md)
    assert meta["chapter_id"] == "CH_001"
    assert meta["title"] == "第一章 --- 恶意正文"
    assert meta["word_count"] == str(len(prose))
    assert meta["published_at"]
    assert meta["status"] == "published"
    assert body == prose.strip()
    assert "word_count:" not in body and "published_at:" not in body


# ── P1-3: TensionTracker / L2Store AMS protocol ─────────────────────────────


def test_init_defaults_includes_tension_architecture_and_all_modules_readable(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    modules = l2.list_modules()
    assert "Tension_Architecture" in modules
    for module in modules:
        assert l2.read(module) is not None
    tension = l2.read("Tension_Architecture")
    assert tension.module_name == "Tension_Architecture"
    assert tension.payload == {}


def test_init_phase_writes_valid_ams_tension_architecture(tmp_path):
    project_dir = tmp_path / "init_tension"
    project_dir.mkdir()
    responses = [
        '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
        '{"setting": "S"}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
        '{"protagonist": {"name": "P"}, "supporting": []}',
    ]
    InitPhaseRunner(project_dir, _ScriptedLLM(responses)).run("测试方向")

    tension_path = project_dir / "l2_nusg" / "Tension_Architecture.json"
    raw = json.loads(tension_path.read_text(encoding="utf-8"))
    assert raw["ams_version"] == "1.0"
    assert raw["module_name"] == "Tension_Architecture"
    assert raw["payload"]["volume_curves"] == []
    assert raw["payload"]["current_curve"]["volume"] == 1

    l2 = L2Store(project_dir)
    for module in l2.list_modules():
        assert l2.read(module) is not None
    assert l2.read("Tension_Architecture").payload["current_curve"]["chapter_in_volume"] == 0


def test_tension_tracker_loads_legacy_bare_file_and_saves_ams_envelope(tmp_path):
    project_dir = tmp_path / "legacy_tension"
    l2_dir = project_dir / "l2_nusg"
    l2_dir.mkdir(parents=True)
    legacy_path = l2_dir / "Tension_Architecture.json"
    legacy_path.write_text(
        json.dumps({
            "volume_curves": [{
                "volume": 2,
                "target_start_tension": 3,
                "target_end_tension": 7,
                "chapter_count": 10,
            }],
            "current_curve": {
                "volume": 2,
                "chapter_in_volume": 4,
                "recent_tension": [5.0],
                "rolling_average": 5.0,
                "next_chapter_target": 5,
                "on_track": True,
                "breathing_time": False,
                "alerts": [],
            },
        }),
        encoding="utf-8",
    )

    tracker = TensionTracker(project_dir)
    loaded = tracker.load()
    assert loaded["current_curve"]["volume"] == 2
    assert loaded["volume_curves"][0]["chapter_count"] == 10

    tracker.update(6.0, 5)
    stored_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert stored_raw["module_name"] == "Tension_Architecture"
    assert stored_raw["payload"]["current_curve"]["chapter_in_volume"] == 5
    doc = L2Store(project_dir).read("Tension_Architecture")
    assert doc is not None
    assert doc.payload["current_curve"]["volume"] == 2
    assert doc.payload["current_curve"]["recent_tension"][-1] == 6.0


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '{"current_curve": []}',
        '{"current_curve": "bad"}',
        '{"volume_curves": {}}',
        '{"ams_version": "1.0", "module_name": "Tension_Architecture", "payload": []}',
    ],
)
def test_tension_tracker_load_rejects_invalid_root_and_shapes(tmp_path, raw):
    l2_dir = tmp_path / "l2_nusg"
    l2_dir.mkdir(parents=True)
    tension_path = l2_dir / "Tension_Architecture.json"
    tension_path.write_text(raw, encoding="utf-8")

    with pytest.raises(ValueError):
        TensionTracker(tmp_path).load()
    with pytest.raises(ValueError):
        TensionTracker(tmp_path).update(5.0, 1)
    assert tension_path.read_text(encoding="utf-8") == raw


# ── P1-4: interact index corruption + stale mappings in workspace lookups ───


def test_interact_index_handles_corrupt_json_and_malformed_buckets(tmp_path, caplog):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    index_path = workspace / ".interact_index.json"

    index_path.write_text("{broken", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert interact_index.get_choice_project("c1", workspace=workspace) is None
    assert any("interact index" in r.getMessage().lower() for r in caplog.records)
    interact_index.register_choice("c1", "proj1", workspace=workspace)
    assert json.loads(index_path.read_text(encoding="utf-8"))["choices"] == {"c1": "proj1"}

    caplog.clear()
    index_path.write_text(json.dumps([1, 2]), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert interact_index.get_poll_project("p1", workspace=workspace) is None
    assert caplog.records

    caplog.clear()
    index_path.write_text(
        json.dumps({"choices": ["bad"], "polls": {"p_ok": "proj_ok"}}), encoding="utf-8"
    )
    with caplog.at_level(logging.WARNING):
        assert interact_index.get_choice_project("c1", workspace=workspace) is None
        assert interact_index.get_poll_project("p_ok", workspace=workspace) == "proj_ok"
    assert caplog.records
    interact_index.register_choice("c2", "proj2", workspace=workspace)
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["choices"] == {"c2": "proj2"}
    assert data["polls"] == {"p_ok": "proj_ok"}

    caplog.clear()
    index_path.write_text(
        json.dumps({"choices": {"c_ok": "proj"}, "polls": ["bad"]}), encoding="utf-8"
    )
    with caplog.at_level(logging.WARNING):
        assert interact_index.get_poll_project("p1", workspace=workspace) is None
        assert interact_index.get_choice_project("c_ok", workspace=workspace) == "proj"
    assert caplog.records


def test_interact_store_workspace_reads_tolerate_stale_index_entries(tmp_path, caplog):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "alias").symlink_to(outside, target_is_directory=True)
    mismatch = workspace / "mismatch"
    mismatch.mkdir()
    (mismatch / "manifest.json").write_text(
        json.dumps({"project_id": "other"}), encoding="utf-8"
    )

    for choice_id, project_id in (
        ("c_missing", "ghost"),
        ("c_escape", "../outside"),
        ("c_symlink", "alias"),
        ("c_mismatch", "mismatch"),
    ):
        interact_index.register_choice(choice_id, project_id, workspace=workspace)
    for poll_id, project_id in (
        ("p_missing", "ghost"),
        ("p_escape", "../outside"),
        ("p_symlink", "alias"),
        ("p_mismatch", "mismatch"),
    ):
        interact_index.register_poll(poll_id, project_id, workspace=workspace)

    store = InteractStore(workspace)
    with caplog.at_level(logging.WARNING):
        for choice_id in ("c_missing", "c_escape", "c_symlink", "c_mismatch"):
            assert store.get_plot_choice(choice_id) is None
        for poll_id in ("p_missing", "p_escape", "p_symlink", "p_mismatch"):
            assert store.get_character_poll(poll_id) is None
        assert store.get_user_vote("u1", "c_missing") is None
        assert store.get_user_vote("u1", "p_escape") is None
        assert store.list_votes("c_symlink") == []
        assert store.list_votes("p_mismatch") == []
    assert any("stale interact index" in r.getMessage() for r in caplog.records)


def test_interact_store_workspace_reads_survive_corrupt_index(tmp_path, caplog):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".interact_index.json").write_text("{broken", encoding="utf-8")
    store = InteractStore(workspace)
    with caplog.at_level(logging.WARNING):
        assert store.get_plot_choice("c1") is None
        assert store.get_character_poll("p1") is None
        assert store.get_user_vote("u1", "c1") is None
        assert store.list_votes("p1") == []
    assert any("interact index" in r.getMessage().lower() for r in caplog.records)


# ── P1-5: _daily_maintenance single-project error isolation ─────────────────


def test_daily_maintenance_isolates_failing_projects_and_keeps_explicit_errors(
    tmp_path, caplog
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    corrupt = _write_project(workspace, "a_corrupt_db")
    (corrupt / "novel.db").write_bytes(b"not a sqlite database")

    linked = _write_project(workspace, "b_symlink_db")
    outside_db = tmp_path / "outside.db"
    outside_db.write_bytes(b"")
    (linked / "novel.db").symlink_to(outside_db)

    good = _write_project(workspace, "z_good")
    svc = InteractService(good)
    choice = svc.create_plot_choice(
        "z_good",
        1,
        "CH_001",
        "选择？",
        "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
        deadline_days=-1,
    )

    orch = NovelOrchestrator(workspace, llm=None)
    with caplog.at_level(logging.WARNING):
        orch._daily_maintenance()

    assert svc.get_plot_choice(choice.choice_id).status == "resolved"
    messages = [record.getMessage() for record in caplog.records]
    assert any("a_corrupt_db" in message and "maintenance" in message for message in messages)
    assert any("b_symlink_db" in message and "maintenance" in message for message in messages)

    with pytest.raises(ValueError):
        orch._daily_maintenance("b_symlink_db")
    with pytest.raises(sqlite3.DatabaseError):
        orch._daily_maintenance("a_corrupt_db")
