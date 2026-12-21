"""Regression tests for historical review batch 1 (PG-backed)."""
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n3_character, make_n4_narrative
from ai_novel.api.server import app
from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import (
    BeatSheet,
    ChapterState,
    ChapterSummary,
    CharacterDelta,
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import parse_window
from tests._pg_helpers import create_project


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}, '
    '{"volume": 2, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "Lin"}, "supporting": []}',
]


def _init_project(name="batch one"):
    orch = NovelOrchestrator(FakeLLM(INIT))
    pid = orch.init_project(name)
    return orch, pid


def _commit(orch, pid, result):
    result = dict(result)
    if "chapter_seq" not in result:
        beat = result.get("n5_beat_sheet")
        chapter_id = getattr(beat, "chapter_id", "") if beat is not None else ""
        try:
            result["chapter_seq"] = int(str(chapter_id).split("_")[-1])
        except ValueError:
            manifest = ProjectRepository().get(pid)
            result["chapter_seq"] = int((manifest.progress if manifest else {}).get("current_chapter", 0) or 0) + 1
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit(pid, result)


# ── 1. CharacterGraph edge metadata + dedupe ────────────────────────────────

def test_add_edge_updates_in_place_and_preserves_metadata():
    cg = CharacterGraph()
    cg.get_or_create_node("CHAR_A", name="A")
    cg.get_or_create_node("CHAR_B", name="B")
    edge = cg.add_edge("CHAR_A", "CHAR_B", relation_type="ally", intensity=0.4, direction="friendly")
    edge.sentiment = {"from_perspective": 0.6, "to_perspective": -0.3}
    edge.status = "paused"
    edge.since_chapter = "CH_001"
    edge.last_affected = "CH_002"
    edge.affecting_event = "EVT_001"
    edge.resolution_hint = "later"

    updated = cg.add_edge("CHAR_A", "CHAR_B", relation_type="rival", intensity=0.9, direction="hostile")
    assert updated is edge
    assert updated.edge_id == edge.edge_id
    assert len(cg.edges) == 1
    assert (updated.relation_type, updated.intensity, updated.direction) == ("rival", 0.9, "hostile")
    assert updated.sentiment == {"from_perspective": 0.6, "to_perspective": -0.3}
    assert updated.status == "paused"
    assert updated.since_chapter == "CH_001"
    assert updated.last_affected == "CH_002"
    assert updated.affecting_event == "EVT_001"
    assert updated.resolution_hint == "later"


def test_historical_duplicate_edges_are_merged_for_unordered_pair():
    cg = CharacterGraph({
        "edges": [
            {
                "edge_id": "EDGE_001",
                "from_id": "CHAR_A",
                "to_id": "CHAR_B",
                "relation_type": "ally",
                "intensity": 0.3,
                "direction": "friendly",
                "since_chapter": "CH_001",
                "resolution_hint": "hint",
            },
            {
                "edge_id": "EDGE_002",
                "from_id": "CHAR_B",
                "to_id": "CHAR_A",
                "relation_type": "rival",
                "intensity": 0.8,
                "direction": "hostile",
                "last_affected": "CH_009",
            },
        ],
    })
    assert len(cg.edges) == 1
    edge = cg.edges[0]
    assert edge.edge_id == "EDGE_002"
    assert (edge.from_id, edge.to_id) == ("CHAR_B", "CHAR_A")
    assert (edge.relation_type, edge.intensity, edge.direction) == ("rival", 0.8, "hostile")
    assert edge.last_affected == "CH_009"
    assert edge.since_chapter == "CH_001"
    assert edge.resolution_hint == "hint"

    cg.edges.append(edge.model_copy(update={"edge_id": "EDGE_003"}))
    cg.add_edge("CHAR_B", "CHAR_A", relation_type="ally")
    assert len(cg.edges) == 1
    assert cg.edges[0].edge_id == "EDGE_003"
    assert cg.edges[0].relation_type == "ally"


def test_historical_duplicate_edge_canonical_values_not_overwritten_by_earlier():
    cg = CharacterGraph({
        "edges": [
            {
                "edge_id": "EDGE_001",
                "from_id": "CHAR_A",
                "to_id": "CHAR_B",
                "relation_type": "ally",
                "intensity": 0.2,
                "direction": "friendly",
                "status": "paused",
                "since_chapter": "CH_001",
                "last_affected": "CH_002",
                "affecting_event": "EVT_OLD",
                "resolution_hint": "old hint",
                "sentiment": {"from_perspective": 0.5, "to_perspective": -0.5},
            },
            {
                "edge_id": "EDGE_002",
                "from_id": "CHAR_B",
                "to_id": "CHAR_A",
                "relation_type": "rival",
                "intensity": 0.9,
                "direction": "hostile",
                "status": "active",
                "since_chapter": "CH_005",
                "last_affected": "CH_009",
                "affecting_event": "EVT_NEW",
                "resolution_hint": "new hint",
                "sentiment": {"from_perspective": -0.4, "to_perspective": 0.7},
            },
        ],
    })
    assert len(cg.edges) == 1
    edge = cg.edges[0]
    assert edge.edge_id == "EDGE_002"
    assert (edge.from_id, edge.to_id) == ("CHAR_B", "CHAR_A")
    assert (edge.relation_type, edge.intensity, edge.direction) == ("rival", 0.9, "hostile")
    assert edge.status == "active"
    assert edge.since_chapter == "CH_005"
    assert edge.last_affected == "CH_009"
    assert edge.affecting_event == "EVT_NEW"
    assert edge.resolution_hint == "new hint"
    assert edge.sentiment == {"from_perspective": -0.4, "to_perspective": 0.7}


def test_historical_duplicate_edge_canonical_fills_only_missing_metadata():
    cg = CharacterGraph({
        "edges": [
            {
                "edge_id": "EDGE_001",
                "from_id": "CHAR_A",
                "to_id": "CHAR_B",
                "status": "paused",
                "since_chapter": "CH_001",
                "last_affected": "CH_002",
                "affecting_event": "EVT_001",
                "sentiment": {"from_perspective": 0.5, "to_perspective": 0.25},
            },
            {
                "edge_id": "EDGE_002",
                "from_id": "CHAR_B",
                "to_id": "CHAR_A",
                "since_chapter": "CH_005",
            },
        ],
    })
    assert len(cg.edges) == 1
    edge = cg.edges[0]
    assert edge.edge_id == "EDGE_002"
    assert edge.since_chapter == "CH_005"
    assert edge.last_affected == "CH_002"
    assert edge.affecting_event == "EVT_001"
    assert edge.status == "active"
    assert edge.sentiment == {"from_perspective": 0.25, "to_perspective": 0.5}


# ── 2. BeatSheet.tension_profile normalization ──────────────────────────────

@pytest.mark.parametrize("bad_value", [None, [], ["x"], "bad", 3])
def test_beatsheet_normalizes_invalid_tension_profile(bad_value):
    beat = BeatSheet(chapter_id="CH_001", structural_role="setup", tension_profile=bad_value)
    assert beat.tension_profile == {}


def test_beatsheet_preserves_valid_tension_profile():
    profile = {"opening_beat_tension": 2, "climax_tension": 7}
    beat = BeatSheet(chapter_id="CH_001", structural_role="setup", tension_profile=profile)
    assert beat.tension_profile == profile


# ── 3. Relationship targets + timeline snapshot use real char IDs ───────────

def test_relationship_target_and_timeline_snapshot_use_real_char_ids(pg_pool):
    orch, pid = _init_project("char ids")
    orch.confirm_project(pid)
    summary = ChapterSummary(
        chapter_id="CH_001",
        summary_200="Lin meets Newbie",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(
                    id="Lin",
                    arc_stage_progress="intro",
                    relationship_change="Newbie: rival",
                )
            ]
        ),
    )
    _commit(orch, pid, {
        "chapter_summary": summary,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "Lin meets Newbie.",
        "n3_character_audit": {
            "new_characters_detected": [{"name": "Newbie", "role": "supporting"}],
        },
        "n4_narrative_decision": {},
    })

    cg = CharacterGraph(L2Store(pid).read_payload("Character_Graph"))
    node_ids = {n.char_id for n in cg.nodes}
    newbie = cg.find_node_by_name("Newbie")
    assert newbie is not None
    assert newbie.char_id in node_ids
    assert "Newbie" not in node_ids
    edge = cg.get_edge_between("PROTAG", newbie.char_id)
    assert edge is not None and edge.relation_type == "rival"
    for e in cg.edges:
        assert e.from_id in node_ids and e.to_id in node_ids

    snapshot = TimelineEngine(pid).get_snapshot("CH_001")
    assert snapshot is not None
    assert "PROTAG" in snapshot["characters"]
    assert "Lin" not in snapshot["characters"]
    assert len([a for a in cg.appearance_log if a.char_id == newbie.char_id]) == 1


def test_relationship_target_created_when_not_registered(pg_pool):
    orch, pid = _init_project("char create")
    orch.confirm_project(pid)
    summary = ChapterSummary(
        chapter_id="CH_001",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(id="Lin", relationship_change="MysteryFigure: rival"),
            ]
        ),
    )
    _commit(orch, pid, {
        "chapter_summary": summary,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "A new figure appears.",
    })
    cg = CharacterGraph(L2Store(pid).read_payload("Character_Graph"))
    target = cg.find_node_by_name("MysteryFigure")
    assert target is not None
    edge = cg.get_edge_between("PROTAG", target.char_id)
    assert edge is not None and edge.to_id != "MysteryFigure"
    node_ids = {n.char_id for n in cg.nodes}
    assert all(e.from_id in node_ids and e.to_id in node_ids for e in cg.edges)
    target_entries = [a for a in cg.appearance_log if a.char_id == target.char_id]
    assert len(target_entries) == 1
    assert target_entries[0].chapter == "CH_001"
    assert target_entries[0].role_in_chapter == "supporting"
    assert "Relationship change" in target_entries[0].key_action


def test_unregistered_relationship_target_appearance_not_duplicated(pg_pool):
    orch, pid = _init_project("char create dedupe")
    orch.confirm_project(pid)
    summary = ChapterSummary(
        chapter_id="CH_001",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(id="Lin", relationship_change="MysteryFigure: rival"),
                CharacterDelta(id="Lin", relationship_change="MysteryFigure: ally"),
                CharacterDelta(id="Ghost", relationship_change="MysteryFigure: wary"),
            ]
        ),
    )
    _commit(orch, pid, {
        "chapter_summary": summary,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "MysteryFigure appears.",
    })
    cg = CharacterGraph(L2Store(pid).read_payload("Character_Graph"))
    target = cg.find_node_by_name("MysteryFigure")
    assert target is not None
    target_entries = [a for a in cg.appearance_log if a.char_id == target.char_id]
    assert len(target_entries) == 1
    assert target_entries[0].chapter == "CH_001"
    assert target_entries[0].role_in_chapter == "supporting"


def test_relationship_target_already_logged_by_delta_not_duplicated(pg_pool):
    orch, pid = _init_project("char delta precedence")
    orch.confirm_project(pid)
    summary = ChapterSummary(
        chapter_id="CH_001",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(id="MysteryFigure", arc_stage_progress="first appearance"),
                CharacterDelta(id="Lin", relationship_change="MysteryFigure: rival"),
            ]
        ),
    )
    _commit(orch, pid, {
        "chapter_summary": summary,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "MysteryFigure appears.",
    })
    cg = CharacterGraph(L2Store(pid).read_payload("Character_Graph"))
    target = cg.find_node_by_name("MysteryFigure")
    assert target is not None
    target_entries = [a for a in cg.appearance_log if a.char_id == target.char_id]
    assert len(target_entries) == 1


# ── 4. Tension commit logic + tracker volume ────────────────────────────────

def test_tension_tracker_update_accepts_optional_volume(pg_pool):
    create_project("p_vol")
    tracker = TensionTracker("p_vol")
    result = tracker.update(5.0, 1, volume=2)
    assert result["curve"]["volume"] == 2
    assert tracker.load()["current_curve"]["volume"] == 2

    result2 = tracker.update(4.0, 2)
    assert result2["curve"]["volume"] == 2


def test_commit_tension_all_zero_profile_falls_back_and_passes_volume(pg_pool):
    orch, pid = _init_project("tension zero")
    orch.confirm_project(pid)
    ProjectRepository().update_progress(pid, {"current_chapter": 10})

    beat = BeatSheet(
        chapter_id="CH_011",
        structural_role="SETUP",
        tension_profile={
            "opening_beat_tension": 0,
            "inciting_incident_tension": 0,
            "development_tension": 0,
            "climax_tension": 0,
            "resolution_tension": 0,
        },
    )
    _commit(orch, pid, {"n5_beat_sheet": beat, "n7_prose": "quiet chapter"})

    curve = TensionTracker(pid).load()["current_curve"]
    assert curve["volume"] == 2
    assert curve["chapter_in_volume"] == 1
    assert curve["recent_tension"][-1] == pytest.approx(5.0)


class _BadTensionBeat:
    chapter_id = "CH_001"
    chapter_title = ""
    structural_role = "SETUP"
    has_plot_choice = False
    plot_choice_hint = ""
    plot_choice = {}

    def model_dump(self):
        return {
            "chapter_id": "CH_001",
            "chapter_title": "",
            "structural_role": "SETUP",
            "tension_profile": ["not", "a", "dict"],
            "state_deltas": {},
            "has_plot_choice": False,
        }


def test_commit_handles_non_dict_tension_profile(pg_pool):
    orch, pid = _init_project("tension junk")
    orch.confirm_project(pid)
    _commit(orch, pid, {"n5_beat_sheet": _BadTensionBeat(), "n7_prose": "prose"})

    curve = TensionTracker(pid).load()["current_curve"]
    assert curve["recent_tension"][-1] == pytest.approx(5.0)


# ── 5. Window validation + manual flow ──────────────────────────────────────

@pytest.mark.parametrize("bad", [123, None, ["x"], {"a": 1}, b"02:00-06:00"])
def test_parse_window_non_string_raises_value_error(bad):
    with pytest.raises(ValueError):
        parse_window(bad)


def test_confirm_project_normalizes_empty_time_window(pg_pool):
    orch, pid = _init_project("empty window")
    result = orch.confirm_project(pid, preferred_time_window="")
    assert result["status"] == "confirmed"
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.schedule["preferred_time_window"] is None


@pytest.mark.parametrize("bad_window", ["not-a-window", 123])
def test_record_manual_chapter_handles_invalid_window(pg_pool, caplog, bad_window):
    orch, pid = _init_project("manual bad window")
    orch.confirm_project(pid)
    ProjectRepository().update_progress(pid, {"current_chapter": 1})
    ProjectRepository().update_schedule(pid, {"preferred_time_window": bad_window, "frequency_hours": 2})

    before = datetime.now(timezone.utc)
    with caplog.at_level(logging.WARNING):
        orch.record_manual_chapter(pid)
    after = datetime.now(timezone.utc)

    row = QueueRepository().get(pid)
    assert row is not None
    assert row["last_chapter_seq"] == 1
    assert row["chapters_today"] == 1
    next_at = row["scheduled_at"]
    if isinstance(next_at, str):
        next_at = datetime.fromisoformat(next_at)
    assert before + timedelta(hours=2) - timedelta(seconds=5) <= next_at
    assert next_at <= after + timedelta(hours=2) + timedelta(seconds=5)
    saved = ProjectRepository().get(pid)
    assert datetime.fromisoformat(saved.schedule["next_scheduled_at"]) == next_at
    assert any("invalid preferred_time_window" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad_window", ["not-a-window", 123])
def test_next_generation_time_handles_invalid_window(pg_pool, caplog, bad_window):
    orch, pid = _init_project("next time bad window")
    orch.confirm_project(pid)
    ProjectRepository().update_schedule(pid, {"preferred_time_window": bad_window, "frequency_hours": 2})

    before = datetime.now(timezone.utc)
    with caplog.at_level(logging.WARNING):
        next_at = orch._next_generation_time(pid)
    after = datetime.now(timezone.utc)

    assert next_at.tzinfo is not None
    assert before + timedelta(hours=2) - timedelta(seconds=5) <= next_at
    assert next_at <= after + timedelta(hours=2) + timedelta(seconds=5)
    assert any("invalid preferred_time_window" in r.getMessage() for r in caplog.records)


# ── 6. Vote weight cap ──────────────────────────────────────────────────────

def _seed_votes(pg_pool, project_id, choice_id, option_id="opt_a", count=11, chapter_seq=10):
    with pg_pool.transaction() as conn:
        for i in range(count):
            uid = f"reader_{i}"
            conn.execute(
                "INSERT INTO users (user_id, nickname, api_token) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (uid, uid, f"tok_{uid}"),
            )
            conn.execute(
                "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (%s, %s, %s)",
                (uid, project_id, chapter_seq),
            )
            conn.execute(
                "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (%s, %s, %s, %s)",
                (uid, choice_id, option_id, project_id),
            )


def _create_choice_row(pg_pool, project_id, choice_id):
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, chapter_title, question, options, status, deadline) "
            "VALUES (%s, %s, 1, 'C1', 'Q?', '[]'::jsonb, 'active', NOW() + INTERVAL '1 day')",
            (choice_id, project_id),
        )


def test_vote_weight_fails_closed_when_project_missing(pg_pool):
    choice = SimpleNamespace(choice_id="choice_1", project_id="missing_book")
    effective, winner = NovelOrchestrator(llm=None)._resolve_plot_choice(choice)
    assert (effective, winner) == (False, None)


def test_vote_weight_caps_progress_even_below_three_published(pg_pool):
    create_project("book_low", status="serializing", title="Book", genre="g", progress={"current_chapter": 2})
    _create_choice_row(pg_pool, "book_low", "choice_low")
    _seed_votes(pg_pool, "book_low", "choice_low", option_id="opt_a")
    choice = SimpleNamespace(choice_id="choice_low", project_id="book_low")

    effective, winner = NovelOrchestrator(llm=None)._resolve_plot_choice(choice)
    assert (effective, winner) == (False, None)


def test_vote_weight_still_counts_eligible_readers_at_published_cap(pg_pool):
    create_project("book_ten", status="serializing", title="Book", genre="g", progress={"current_chapter": 10})
    _create_choice_row(pg_pool, "book_ten", "choice_ten")
    _seed_votes(pg_pool, "book_ten", "choice_ten", option_id="opt_a")
    choice = SimpleNamespace(choice_id="choice_ten", project_id="book_ten")

    effective, winner = NovelOrchestrator(llm=None)._resolve_plot_choice(choice)
    assert (effective, winner) == (True, "opt_a")


# ── 7. Stats returns accurate PG values ─────────────────────────────────────

def test_stats_returns_project_progress_and_words(pg_pool):
    create_project(
        "ok_project",
        status="serializing",
        title="OK",
        genre="g",
        progress={"current_chapter": 2, "total_published_words": 100},
    )
    ok = TestClient(app).get("/api/novels/ok_project/stats")
    assert ok.status_code == 200
    assert ok.json()["data"]["total_chapters"] == 2
    assert ok.json()["data"]["total_words"] == 100


# ── 8. N4 / POV / flashback / reader_context non-dict guards ────────────────

@pytest.mark.parametrize("bad_n4", [
    "not-a-dict",
    ["not", "a", "dict"],
    {"pov_decision": "bad", "flashback_annotation": ["bad"], "reader_context": 123},
    {"pov_decision": ["bad"], "flashback_annotation": "bad"},
])
def test_commit_handles_non_dict_n4_payloads(pg_pool, bad_n4):
    orch, pid = _init_project("bad n4 commit")
    orch.confirm_project(pid)
    _commit(orch, pid, {
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "prose",
        "n4_narrative_decision": bad_n4,
    })
    assert ChapterRepository().get(pid, 1) is not None
    assert POVRegistry(pid).get_pov_for_chapter("CH_001") == "PROTAG"


def test_nodes_normalize_non_dict_n4_fields(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    l1 = L1Buffer("p1")
    l3 = L3Builder("p1")

    state = ChapterState(project_id="p1", chapter_seq=2)
    state.n4_narrative_decision = "not-a-dict"
    out = make_n4_narrative(FakeLLM(['{"branch_type": "aggressive"}']), l2, l1, l3)(state)
    assert out["n4_narrative_decision"]["branch_type"] == "aggressive"

    state2 = ChapterState(project_id="p1", chapter_seq=2)
    state2.n4_narrative_decision = {"reader_context": "not-a-dict"}
    out2 = make_n4_narrative(FakeLLM(['{"branch_type": "aggressive"}']), l2, l1, l3)(state2)
    assert out2["n4_narrative_decision"]["branch_type"] == "aggressive"

    state3 = ChapterState(project_id="p1", chapter_seq=2)
    state3.n4_narrative_decision = {
        "pov_decision": "bad",
        "flashback_annotation": "bad",
        "reader_context": "bad",
    }
    out3 = make_n3_character(FakeLLM(['{"consistency_score": 9}']), l2, l1, l3)(state3)
    assert out3["n3_character_audit"]["consistency_score"] == 9


def test_apply_reader_decisions_normalizes_non_dict_state(pg_pool):
    orch, pid = _init_project("reader state")
    interact = InteractService()
    opts = [
        PlotOption(option_id="opt_a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="opt_b", label="B", title="B", description="", hint=""),
    ]
    choice = interact.create_plot_choice(pid, 1, "CH_001", "Q?", "", opts)
    interact.close_plot_choice(choice.choice_id, winner_option_id="opt_a")

    state = ChapterState(project_id=pid, chapter_seq=2)
    state.n4_narrative_decision = "not-a-dict"
    orch._apply_reader_decisions(pid, 2, state)
    assert isinstance(state.n4_narrative_decision, dict)
    assert "reader_context" in state.n4_narrative_decision
