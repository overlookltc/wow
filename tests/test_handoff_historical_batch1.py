"""Regression tests for historical review batch 1."""
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n3_character, make_n4_narrative
from ai_novel.api.server import app
from ai_novel.db.connection import DBManager
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.db.schema import init_platform_db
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
    ProjectManifest,
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import parse_window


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


@pytest.fixture(autouse=True)
def _close_db():
    yield
    DBManager.close_all()


def _init_project(tmp_path, name="batch one"):
    orch = NovelOrchestrator(tmp_path, FakeLLM(INIT))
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
            manifest = json.loads((Path(orch.workspace) / pid / "manifest.json").read_text(encoding="utf-8"))
            result["chapter_seq"] = int(manifest["progress"].get("current_chapter", 0) or 0) + 1
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit(pid, result)


def _write_manifest(project_dir, **updates):
    path = project_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in updates.items():
        if key == "schedule" and isinstance(value, dict):
            data.setdefault("schedule", {}).update(value)
        elif key == "progress" and isinstance(value, dict):
            data.setdefault("progress", {}).update(value)
        else:
            data[key] = value
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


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
    # The later duplicate is canonical for IDs, endpoints and relation attributes.
    assert edge.edge_id == "EDGE_002"
    assert (edge.from_id, edge.to_id) == ("CHAR_B", "CHAR_A")
    assert (edge.relation_type, edge.intensity, edge.direction) == ("rival", 0.8, "hostile")
    assert edge.last_affected == "CH_009"
    # Missing fields on the canonical edge are filled from the earlier duplicate.
    assert edge.since_chapter == "CH_001"
    assert edge.resolution_hint == "hint"

    # add_edge also cleans duplicates introduced directly into the edge list.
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
    assert edge.status == "active"  # earlier non-active status must not override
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
    # Canonical edge is reversed (CHAR_B -> CHAR_A), so inherited sentiment swaps perspectives.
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

def test_relationship_target_and_timeline_snapshot_use_real_char_ids(tmp_path):
    orch, pid = _init_project(tmp_path, "char ids")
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

    project_dir = tmp_path / pid
    cg = CharacterGraph(L2Store(project_dir).read_payload("Character_Graph"))
    node_ids = {n.char_id for n in cg.nodes}
    newbie = cg.find_node_by_name("Newbie")
    assert newbie is not None
    assert newbie.char_id in node_ids
    assert "Newbie" not in node_ids  # no dangling raw-name node ID
    edge = cg.get_edge_between("PROTAG", newbie.char_id)
    assert edge is not None and edge.relation_type == "rival"
    for e in cg.edges:
        assert e.from_id in node_ids and e.to_id in node_ids

    snapshot = TimelineEngine(project_dir).get_snapshot("CH_001")
    assert snapshot is not None
    assert "PROTAG" in snapshot["characters"]
    assert "Lin" not in snapshot["characters"]
    # Already logged by new_characters_detected; relationship path must not duplicate.
    assert len([a for a in cg.appearance_log if a.char_id == newbie.char_id]) == 1


def test_relationship_target_created_when_not_registered(tmp_path):
    orch, pid = _init_project(tmp_path, "char create")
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
    cg = CharacterGraph(L2Store(tmp_path / pid).read_payload("Character_Graph"))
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
    assert "关系变更" in target_entries[0].key_action


def test_unregistered_relationship_target_appearance_not_duplicated(tmp_path):
    orch, pid = _init_project(tmp_path, "char create dedupe")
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
    cg = CharacterGraph(L2Store(tmp_path / pid).read_payload("Character_Graph"))
    target = cg.find_node_by_name("MysteryFigure")
    assert target is not None
    target_entries = [a for a in cg.appearance_log if a.char_id == target.char_id]
    assert len(target_entries) == 1
    assert target_entries[0].chapter == "CH_001"
    assert target_entries[0].role_in_chapter == "supporting"


def test_relationship_target_already_logged_by_delta_not_duplicated(tmp_path):
    orch, pid = _init_project(tmp_path, "char delta precedence")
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
    cg = CharacterGraph(L2Store(tmp_path / pid).read_payload("Character_Graph"))
    target = cg.find_node_by_name("MysteryFigure")
    assert target is not None
    target_entries = [a for a in cg.appearance_log if a.char_id == target.char_id]
    assert len(target_entries) == 1


# ── 4. Tension commit logic + tracker volume ────────────────────────────────

def test_tension_tracker_update_accepts_optional_volume(tmp_path):
    tracker = TensionTracker(tmp_path)
    result = tracker.update(5.0, 1, volume=2)
    assert result["curve"]["volume"] == 2
    assert tracker.load()["current_curve"]["volume"] == 2

    # Legacy two-argument call stays compatible and keeps the stored volume.
    result2 = tracker.update(4.0, 2)
    assert result2["curve"]["volume"] == 2


def test_commit_tension_all_zero_profile_falls_back_and_passes_volume(tmp_path):
    orch, pid = _init_project(tmp_path, "tension zero")
    orch.confirm_project(pid)
    project_dir = tmp_path / pid
    _write_manifest(project_dir, progress={"current_chapter": 10})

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

    curve = TensionTracker(project_dir).load()["current_curve"]
    assert curve["volume"] == 2
    assert curve["chapter_in_volume"] == 1
    # SETUP fallback [3, 5, 6, 7, 4] averages to 5.0 rather than all-zero 0.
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


def test_commit_handles_non_dict_tension_profile(tmp_path):
    orch, pid = _init_project(tmp_path, "tension junk")
    orch.confirm_project(pid)
    project_dir = tmp_path / pid
    _commit(orch, pid, {"n5_beat_sheet": _BadTensionBeat(), "n7_prose": "prose"})

    curve = TensionTracker(project_dir).load()["current_curve"]
    assert curve["recent_tension"][-1] == pytest.approx(5.0)


# ── 5. Window validation + manual flow ──────────────────────────────────────

@pytest.mark.parametrize("bad", [123, None, ["x"], {"a": 1}, b"02:00-06:00"])
def test_parse_window_non_string_raises_value_error(bad):
    with pytest.raises(ValueError):
        parse_window(bad)


def test_confirm_project_normalizes_empty_time_window(tmp_path):
    orch, pid = _init_project(tmp_path, "empty window")
    result = orch.confirm_project(pid, preferred_time_window="")
    assert result["status"] == "confirmed"
    manifest = json.loads((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schedule"]["preferred_time_window"] is None


@pytest.mark.parametrize("bad_window", ["not-a-window", 123])
def test_record_manual_chapter_handles_invalid_window(tmp_path, caplog, bad_window):
    orch, pid = _init_project(tmp_path, "manual bad window")
    orch.confirm_project(pid)
    project_dir = tmp_path / pid
    _write_manifest(
        project_dir,
        progress={"current_chapter": 1},
        schedule={"preferred_time_window": bad_window, "frequency_hours": 2},
    )

    before = datetime.now(timezone.utc)
    with caplog.at_level(logging.WARNING):
        orch.record_manual_chapter(pid)
    after = datetime.now(timezone.utc)

    row = QueueRepository(project_dir / "novel.db").get(pid)
    assert row is not None
    assert row["last_chapter_seq"] == 1
    assert row["chapters_today"] == 1
    next_at = datetime.fromisoformat(row["scheduled_at"])
    assert before + timedelta(hours=2) - timedelta(seconds=5) <= next_at
    assert next_at <= after + timedelta(hours=2) + timedelta(seconds=5)
    saved = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(saved["schedule"]["next_scheduled_at"]) == next_at
    assert any("invalid preferred_time_window" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad_window", ["not-a-window", 123])
def test_next_generation_time_handles_invalid_window(tmp_path, caplog, bad_window):
    orch, pid = _init_project(tmp_path, "next time bad window")
    orch.confirm_project(pid)
    _write_manifest(
        tmp_path / pid,
        schedule={"preferred_time_window": bad_window, "frequency_hours": 2},
    )

    before = datetime.now(timezone.utc)
    with caplog.at_level(logging.WARNING):
        next_at = orch._next_generation_time(pid)
    after = datetime.now(timezone.utc)

    assert next_at.tzinfo is not None
    assert before + timedelta(hours=2) - timedelta(seconds=5) <= next_at
    assert next_at <= after + timedelta(hours=2) + timedelta(seconds=5)
    assert any("invalid preferred_time_window" in r.getMessage() for r in caplog.records)


# ── 6. Vote weight cap ──────────────────────────────────────────────────────

def _seed_votes(workspace, project_id, choice_id, option_id="opt_a", count=11, chapter_seq=10):
    db = workspace / "platform.db"
    init_platform_db(db)
    conn = sqlite3.connect(db)
    for i in range(count):
        uid = f"reader_{i}"
        conn.execute(
            "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) "
            "VALUES (?, ?, ?, 't', 't')",
            (uid, uid, uid),
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (?, ?, ?)",
            (uid, project_id, chapter_seq),
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
            (uid, choice_id, option_id, project_id),
        )
    conn.commit()
    conn.close()
    DBManager.close_all()


def test_vote_weight_fails_closed_when_manifest_unreadable(tmp_path, caplog):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _seed_votes(workspace, "missing_book", "choice_1", option_id="opt_a")
    choice = SimpleNamespace(choice_id="choice_1", project_id="missing_book")

    with caplog.at_level(logging.WARNING):
        effective, winner = NovelOrchestrator(workspace, llm=None)._resolve_plot_choice(choice)

    assert (effective, winner) == (False, None)
    assert any("published=0" in r.getMessage() for r in caplog.records)


def test_vote_weight_caps_progress_even_below_three_published(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = workspace / "book_low"
    project_dir.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id="book_low",
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 2},
    )
    (project_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    _seed_votes(workspace, "book_low", "choice_low", option_id="opt_a")
    choice = SimpleNamespace(choice_id="choice_low", project_id="book_low")

    effective, winner = NovelOrchestrator(workspace, llm=None)._resolve_plot_choice(choice)
    assert (effective, winner) == (False, None)


def test_vote_weight_still_counts_eligible_readers_at_published_cap(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = workspace / "book_ten"
    project_dir.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id="book_ten",
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 10},
    )
    (project_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    _seed_votes(workspace, "book_ten", "choice_ten", option_id="opt_a")
    choice = SimpleNamespace(choice_id="choice_ten", project_id="book_ten")

    effective, winner = NovelOrchestrator(workspace, llm=None)._resolve_plot_choice(choice)
    assert (effective, winner) == (True, "opt_a")


# ── 7. Progress API corrupt manifest fail-closed ────────────────────────────

def _reader(client):
    created = client.post("/api/users")
    data = created.json()["data"]
    return data["user_id"], {"X-User-Token": data["api_token"]}


def test_progress_api_corrupt_manifest_and_bad_progress_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    client = TestClient(app)
    uid, headers = _reader(client)

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{broken", encoding="utf-8")

    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    (bad_shape / "manifest.json").write_text(
        json.dumps({"project_id": "bad_shape", "progress": None}), encoding="utf-8"
    )

    bad_progress_type = tmp_path / "bad_progress_type"
    bad_progress_type.mkdir()
    (bad_progress_type / "manifest.json").write_text(
        json.dumps({"project_id": "bad_progress_type", "progress": []}), encoding="utf-8"
    )

    bad_chapter_value = tmp_path / "bad_chapter_value"
    bad_chapter_value.mkdir()
    (bad_chapter_value / "manifest.json").write_text(
        json.dumps({"project_id": "bad_chapter_value", "progress": {"current_chapter": "nope"}}),
        encoding="utf-8",
    )

    for project_id in ("broken", "bad_shape", "bad_progress_type", "bad_chapter_value"):
        response = client.post(
            f"/api/users/{uid}/progress",
            json={"project_id": project_id, "chapter_seq": 999, "percent": 10},
            headers=headers,
        )
        assert response.status_code == 500
        assert response.json()["detail"] == "Invalid project manifest"

    # Project directory that does not exist keeps the existing compatibility path.
    missing = client.post(
        f"/api/users/{uid}/progress",
        json={"project_id": "no_manifest_here", "chapter_seq": 5, "percent": 10},
        headers=headers,
    )
    assert missing.status_code == 200


# ── 8. /stats error structure manifest guard ────────────────────────────────

def test_stats_rejects_non_dict_manifest_and_progress_with_clean_json(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    client = TestClient(app, raise_server_exceptions=False)

    cases = {
        "list_manifest": [],
        "null_progress": {"project_id": "null_progress", "progress": None},
        "list_progress": {"project_id": "list_progress", "progress": []},
        "string_progress": {"project_id": "string_progress", "progress": "oops"},
    }
    for name, payload in cases.items():
        project_dir = tmp_path / name
        project_dir.mkdir()
        (project_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        response = client.get(f"/api/novels/{name}/stats")
        assert response.status_code == 500
        assert response.json()["detail"] == "Invalid project manifest"

    ok_dir = tmp_path / "ok_project"
    ok_dir.mkdir()
    (ok_dir / "manifest.json").write_text(
        json.dumps({
            "project_id": "ok_project",
            "status": "serializing",
            "title": "OK",
            "genre": "g",
            "created_at": "2026-01-01T00:00:00Z",
            "progress": {"current_chapter": 2, "total_published_words": 100},
        }),
        encoding="utf-8",
    )
    ok = client.get("/api/novels/ok_project/stats")
    assert ok.status_code == 200
    assert ok.json()["data"]["total_chapters"] == 2
    assert ok.json()["data"]["total_words"] == 100


# ── 9. N4 / POV / flashback / reader_context non-dict guards ────────────────

@pytest.mark.parametrize("bad_n4", [
    "not-a-dict",
    ["not", "a", "dict"],
    {"pov_decision": "bad", "flashback_annotation": ["bad"], "reader_context": 123},
    {"pov_decision": ["bad"], "flashback_annotation": "bad"},
])
def test_commit_handles_non_dict_n4_payloads(tmp_path, bad_n4):
    orch, pid = _init_project(tmp_path, "bad n4 commit")
    orch.confirm_project(pid)
    project_dir = tmp_path / pid
    _commit(orch, pid, {
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "prose",
        "n4_narrative_decision": bad_n4,
    })
    assert (project_dir / "chapters" / "CH_001.md").exists()
    assert POVRegistry(project_dir).get_pov_for_chapter("CH_001") == "PROTAG"


def test_nodes_normalize_non_dict_n4_fields(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    l1 = L1Buffer(tmp_path)
    l3 = L3Builder(tmp_path)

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


def test_apply_reader_decisions_normalizes_non_dict_state(tmp_path):
    orch, pid = _init_project(tmp_path, "reader state")
    interact = InteractService(tmp_path / pid)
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
