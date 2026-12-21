"""Stage P4-1 PG tests: L2Store, L2 engines, and DataLifecycle cold archives."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.data_lifecycle import DataLifecycle
from ai_novel.memory.graph_validator import GraphValidator
from ai_novel.memory.l2_store import L2Store, coerce_ams_business, is_ams_document
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.seed_manager import SeedManager, build_volume_gates
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import AMSDocument, ProjectManifest, SeedOperation


def _create_project(project_id: str = "book_p4_l2") -> str:
    manifest = ProjectManifest(
        project_id=project_id,
        status="serializing",
        title="L2 测试书",
        genre="fantasy",
        created_at=datetime.now(timezone.utc),
    )
    ProjectRepository().create(manifest)
    return project_id


def test_l2_store_crud_defaults_filter_size_and_validation(pg_pool):
    pid = _create_project()
    l2 = L2Store(pid)

    assert l2.list_modules() == []
    assert l2.read("World_Codex") is None
    assert l2.read_payload("World_Codex") == {}
    assert L2Store.directory_size_bytes(pid) == 0

    l2.init_defaults(pid)
    modules = l2.list_modules()
    assert len(modules) == 13
    assert "Tension_Architecture" in modules
    assert "Character_Graph" in modules
    assert "Timeline_Engine" in modules
    assert "POV_Registry" in modules
    assert L2Store.directory_size_bytes(pid) > 0

    # Character_Graph filtering keeps matching nodes and incident edges.
    cg = CharacterGraph()
    cg.get_or_create_node("CHAR_A", name="林枫")
    cg.get_or_create_node("CHAR_B", name="苏晚")
    cg.get_or_create_node("CHAR_C", name="路人")
    cg.add_edge("CHAR_A", "CHAR_B", relation_type="ally", intensity=0.8, direction="friendly")
    cg.add_edge("CHAR_B", "CHAR_C", relation_type="rival", intensity=0.5, direction="hostile")
    l2.write(
        AMSDocument(
            agent_id="character-psychologist",
            module_name="Character_Graph",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload=cg.to_payload(),
        )
    )

    filtered = l2.filter("Character_Graph", characters=["林枫"])
    assert [n["char_id"] for n in filtered["nodes"]] == ["CHAR_A"]
    assert len(filtered["edges"]) == 1
    assert {filtered["edges"][0]["from_id"], filtered["edges"][0]["to_id"]} == {"CHAR_A", "CHAR_B"}

    # Strict JSONB rejects NaN / Infinity.
    with pytest.raises(ValueError):
        l2.write(
            AMSDocument(
                agent_id="editor",
                module_name="Prose_Style_Guide",
                module_type="L2_GLOBAL_STATE",
                updated_by="test",
                payload={"temperature": float("nan")},
            )
        )
    with pytest.raises(ValueError):
        l2.write(
            AMSDocument(
                agent_id="editor",
                module_name="Prose_Style_Guide",
                module_type="L2_GLOBAL_STATE",
                updated_by="test",
                payload={"score": float("inf")},
            )
        )

    # Path segment validation.
    with pytest.raises(ValueError):
        L2Store("../escape")

    # Delete removes single module.
    assert l2.delete("Visual_DNA") is True
    assert l2.delete("Visual_DNA") is False
    assert l2.read("Visual_DNA") is None


def test_l2_store_transaction_rollback(pg_pool):
    pid = _create_project("book_p4_tx")
    l2 = L2Store(pid)

    with pytest.raises(RuntimeError, match="boom"):
        with pg_pool.transaction() as conn:
            l2.write(
                AMSDocument(
                    agent_id="world-builder",
                    module_name="World_Codex",
                    module_type="L2_GLOBAL_STATE",
                    updated_by="test",
                    payload={"setting": "rolled_back"},
                ),
                conn=conn,
            )
            assert l2.read_payload("World_Codex", conn=conn) == {"setting": "rolled_back"}
            raise RuntimeError("boom")

    assert l2.read("World_Codex") is None


def test_ams_pure_helpers():
    doc = {"ams_version": "1.0", "module_name": "POV_Registry", "payload": {"a": 1}}
    assert is_ams_document(doc) is True
    assert is_ams_document({"a": 1}) is False

    env, business = coerce_ams_business(doc, {"b": []})
    assert env is doc
    assert business == {"a": 1, "b": []}

    with pytest.raises(ValueError):
        coerce_ams_business({"ams_version": "1.0", "payload": []}, {})


def test_timeline_engine_pg_and_snapshots(pg_pool):
    pid = _create_project("book_p4_tl")
    tl = TimelineEngine(pid)

    eid1 = tl.add_event("CH_002", event_type="conflict", description="冲突", characters=["PROTAG"])
    eid2 = tl.add_event("CH_010", event_type="betrayal_reveal", description="背叛", characters=["PROTAG"])
    assert eid1 == "EVT_001"
    assert eid2 == "EVT_002"

    jid = tl.add_time_jump("CH_010", "CH_011", "三年", reason="闭关")
    assert jid == "TJ_001"
    fid = tl.add_flashback("CH_011", "贞观元年", "PROTAG", trigger="玉佩", duration="full_chapter")
    assert fid == "FB_001"

    since = tl.get_events_since("CH_005")
    assert [e["event_id"] for e in since] == ["EVT_002"]
    assert tl.get_events_since("CH_001", event_type="betrayal_reveal")[0]["event_id"] == "EVT_002"

    tl.store_snapshot("CH_008", "贞观元年", {"PROTAG": {"arc_phase": 1}}, {"era": "贞观"}, ["SEED_01"])
    snap = tl.get_snapshot("CH_008")
    assert snap is not None
    assert snap["characters"]["PROTAG"]["arc_phase"] == 1
    assert tl.get_snapshot("CH_999") is None

    # Transaction rollback isolates TimelineEngine writes.
    with pytest.raises(RuntimeError, match="abort"):
        with pg_pool.transaction() as conn:
            tl.add_event("CH_012", description="should rollback", conn=conn)
            raise RuntimeError("abort")
    assert len(tl.load()["events"]) == 2


def test_pov_registry_pg_and_balance(pg_pool):
    pid = _create_project("book_p4_pov")
    pov = POVRegistry(pid)

    pov.register_pov("CHAR_B", "CH_003", distance="close")
    pov.register_pov("CHAR_B", "CH_004", distance="distant")  # idempotent
    assert len(pov.load()["pov_characters"]) == 1

    for i in range(1, 5):
        pov.assign_chapter(f"CH_{i:03d}", "PROTAG")
    pov.assign_chapter("CH_005", "CHAR_B", knowledge_gained=["secret"])
    assert pov.get_pov_for_chapter("CH_005") == "CHAR_B"
    assert pov.get_pov_for_chapter("CH_999") is None

    report = pov.balance_check()
    assert report["protag_ratio"] == pytest.approx(0.8)
    assert report["consecutive_non_protag"] == 1
    assert report["within_limits"] is True

    # Multiple non-protag chapters trigger consecutive limit / ratio issues.
    for i in range(6, 14):
        pov.assign_chapter(f"CH_{i:03d}", "CHAR_B")
    bad = pov.balance_check()
    assert bad["within_limits"] is False
    assert bad["hard_constraint_triggered"] is True


def test_tension_tracker_pg_and_validation(pg_pool):
    pid = _create_project("book_p4_tension")
    l2 = L2Store(pid)
    tracker = TensionTracker(pid)

    # Empty defaults work.
    initial = tracker.load()
    assert initial["current_curve"]["volume"] == 1

    # Three consecutive peak chapters force breathing time.
    tracker.update(9.0, 1)
    tracker.update(9.5, 2)
    r3 = tracker.update(9.2, 3)
    assert r3["verdict"] == "FORCE_BREATHE"
    assert r3["curve"]["breathing_time"] is True

    # Next high tension chapter is rejected.
    r4 = tracker.update(6.0, 4)
    assert r4["verdict"] == "REJECT"
    assert r4["curve"]["on_track"] is False

    # Rest chapter clears breathing_time.
    r5 = tracker.update(2.0, 5)
    assert r5["curve"]["breathing_time"] is False
    assert r5["curve"]["on_track"] is True

    # Invalid payload shapes raise ValueError without mutating stored data.
    l2.write(
        AMSDocument(
            agent_id="tension-tracker",
            module_name="Tension_Architecture",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"current_curve": "bad", "volume_curves": []},
        )
    )
    with pytest.raises(ValueError):
        tracker.load()
    with pytest.raises(ValueError):
        tracker.update(5.0, 6)

    l2.write(
        AMSDocument(
            agent_id="tension-tracker",
            module_name="Tension_Architecture",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"current_curve": {}, "volume_curves": {}},
        )
    )
    with pytest.raises(ValueError):
        tracker.load()


def test_character_graph_validator_and_seed_manager_domains():
    cg = CharacterGraph()
    cg.get_or_create_node("PROTAG", name="主角")
    cg.get_or_create_node("ALLY", name="同伴")
    cg.get_or_create_node("ORPHAN", name="孤儿")
    edge = cg.add_edge("PROTAG", "ALLY", relation_type="ally", intensity=0.6, direction="friendly")
    validator = GraphValidator(cg)
    assert validator.check_orphan_nodes() == ["ORPHAN"]
    alert = validator.check_sentiment_jump(edge.edge_id, 0.9, 0.0)
    assert alert["alert"] is True

    gates = build_volume_gates([{"volume": 1, "chapters": 10}, {"volume": 2, "chapters": 20}])
    sm = SeedManager({"convergence_protocol": {"per_volume_gates": gates}})
    sm.plant_seed("SEED_001", "玉佩谜题", seed_type="main", chapter="CH_001")
    assert sm.apply_operation(SeedOperation(seed_id="SEED_001", new_status="confirmed", reason="clue", chapter="CH_003")) is True
    assert sm.apply_operation(SeedOperation(seed_id="SEED_001", new_status="planted", reason="regress", chapter="CH_004")) is False
    assert sm.get_seed("SEED_001").status == "confirmed"


def test_data_lifecycle_pg_archive_dedupe_and_summary(pg_pool):
    pid = _create_project("book_p4_arch")
    lifecycle = DataLifecycle(pid)

    assert lifecycle.get_full_archive("Character_Graph", "appearance_log") == []
    assert lifecycle.get_archive_summary("Character_Graph", "appearance_log") == {}

    # Below window (20): nothing archived.
    small = [{"chapter": f"CH_{i:03d}", "char_id": "PROTAG"} for i in range(1, 21)]
    assert lifecycle.archive_if_needed("Character_Graph", "appearance_log", small) == small
    assert lifecycle.get_full_archive("Character_Graph", "appearance_log") == []

    # Above window: oldest entries archived into PG l2_archives with summary.
    large = [{"chapter": f"CH_{i:03d}", "char_id": "PROTAG"} for i in range(1, 26)]
    hot = lifecycle.archive_if_needed("Character_Graph", "appearance_log", large)
    assert len(hot) == 20
    assert hot[0]["chapter"] == "CH_006"

    archived = lifecycle.get_full_archive("Character_Graph", "appearance_log")
    assert len(archived) == 5
    assert archived[0]["chapter"] == "CH_001"
    assert archived[-1]["chapter"] == "CH_005"
    assert lifecycle.get_archive_summary("Character_Graph", "appearance_log") == {
        "count": 5,
        "first_entry": "CH_001",
        "last_entry": "CH_005",
    }

    # Re-archiving overlapping entries deduplicates cleanly.
    lifecycle.archive_if_needed("Character_Graph", "appearance_log", large)
    assert len(lifecycle.get_full_archive("Character_Graph", "appearance_log")) == 5

    # Strict JSONB rejects NaN.
    bad_entries = [{"chapter": f"CH_{i:03d}", "val": float("nan")} for i in range(1, 22)]
    with pytest.raises(ValueError):
        lifecycle.archive_if_needed("Character_Graph", "appearance_log", bad_entries)
