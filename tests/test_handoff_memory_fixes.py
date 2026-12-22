"""Regression tests for handoff task package A (memory boundary fixes)."""
import logging
from unittest.mock import patch

import numpy as np
import pytest

from ai_novel.memory.data_lifecycle import DataLifecycle
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.seed_manager import SeedManager
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.vector_store import VectorStore
from ai_novel.models import SeedOperation
from tests._pg_helpers import create_project


class TestSeedManagerHandoffFixes:
    def test_increment_dormancy_rebuilds_alerts_without_duplicates(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "旧种子", seed_type="main", priority="A", chapter="CH_001")
        for _ in range(8):
            sm.increment_dormancy()
        assert len(sm.health.alerts) == 1
        assert sm.health.alerts[0]["seed_id"] == "SED_001"

        sm.apply_operation(SeedOperation(
            seed_id="SED_001", new_status="resolved", reason="done", chapter="CH_009",
        ))
        sm.increment_dormancy()
        assert sm.health.alerts == []

    def test_increment_dormancy_skips_excluded_ids(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "旧种子", seed_type="main", chapter="CH_001")
        sm.plant_seed("SED_002", "本章新种", seed_type="main", chapter="CH_002")
        sm.increment_dormancy(exclude_ids={"SED_002"})
        assert sm.get_seed("SED_001").dormancy_counter == 1
        assert sm.get_seed("SED_002").dormancy_counter == 0

    def test_advancing_seed_clears_stale_recovery(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "旧种子", seed_type="main", chapter="CH_001")
        for _ in range(5):
            sm.increment_dormancy()
        assert sm.get_seed("SED_001").recovery is not None
        sm.apply_operation(SeedOperation(
            seed_id="SED_001", new_status="advanced", reason="推进", chapter="CH_006",
        ))
        assert sm.get_seed("SED_001").recovery is None
        sm.increment_dormancy()
        assert sm.get_seed("SED_001").recovery is None

    def test_resolved_seed_clears_recovery_on_dormancy_rebuild(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "旧种子", seed_type="main", chapter="CH_001")
        for _ in range(5):
            sm.increment_dormancy()
        sm.get_seed("SED_001").status = "resolved"
        sm.increment_dormancy()
        assert sm.get_seed("SED_001").recovery is None
        assert sm.health.alerts == []

    def test_apply_operation_rejects_invalid_status(self, caplog):
        sm = SeedManager()
        sm.plant_seed("SED_001", "种子", chapter="CH_001")
        with caplog.at_level(logging.WARNING):
            ok = sm.apply_operation(SeedOperation(
                seed_id="SED_001", new_status="bogus", reason="?", chapter="CH_002",
            ))
        assert ok is False
        assert sm.get_seed("SED_001").status == "planted"
        assert any("Invalid seed status" in r.message for r in caplog.records)

    def test_compute_health_overdue_requires_current_chapter(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "种子", chapter="CH_001")
        sm.get_seed("SED_001").target_chapter_range = [1, 10]

        sm.compute_health()
        assert sm.health.overdue == 0
        sm.compute_health(10)
        assert sm.health.overdue == 0
        sm.compute_health(11)
        assert sm.health.overdue == 1

        sm.get_seed("SED_001").status = "resolved"
        sm.compute_health(11)
        assert sm.health.overdue == 0


class TestPOVBalanceHandoffFixes:
    def test_empty_balance_check_has_full_result_shape(self, pg_pool):
        create_project("p_pov")
        pr = POVRegistry("p_pov")
        result = pr.balance_check()
        assert result["within_limits"] is True
        assert result["hard_constraint_triggered"] is False
        assert result["new_povs_in_cooldown"] == 0
        assert result["per_char_consecutive"] == 0
        assert result["issues"] == []

    def test_consecutive_non_protag_hard_constraint(self, pg_pool):
        create_project("p_pov")
        pr = POVRegistry("p_pov")
        pr.assign_chapter("CH_001", "PROTAG")
        for i in range(2, 10):
            pr.assign_chapter(f"CH_{i:03d}", "CHAR_A")
        result = pr.balance_check()
        assert result["consecutive_non_protag"] == 8
        assert any("8 consecutive non-protagonist POV chapters" in issue for issue in result["issues"])
        assert result["hard_constraint_triggered"] is True
        assert result["within_limits"] is False

    def test_active_povs_limit(self, pg_pool):
        create_project("p_pov")
        pr = POVRegistry("p_pov")
        for i in range(1, 14):
            pr.assign_chapter(f"CH_{i:03d}", f"CHAR_{i}")
        result = pr.balance_check()
        assert result["active_povs"] == 13
        assert any("13 recently active POVs" in issue for issue in result["issues"])

    def test_per_char_max_consecutive(self, pg_pool):
        create_project("p_pov")
        pr = POVRegistry("p_pov")
        for i in range(1, 6):
            pr.assign_chapter(f"CH_{i:03d}", "PROTAG")
        for i in range(6, 11):
            pr.assign_chapter(f"CH_{i:03d}", "CHAR_A")
        result = pr.balance_check()
        assert result["per_char_consecutive"] == 5
        assert any("last 5 chapters share the non-protagonist POV CHAR_A" in issue for issue in result["issues"])
        assert result["hard_constraint_triggered"] is False

    def test_new_pov_cooldown(self, pg_pool):
        create_project("p_pov")
        pr = POVRegistry("p_pov")
        for i in range(1, 6):
            pr.assign_chapter(f"CH_{i:03d}", "PROTAG")
        pr.assign_chapter("CH_006", "CHAR_A")
        pr.assign_chapter("CH_007", "CHAR_B")
        result = pr.balance_check()
        assert result["new_povs_in_cooldown"] == 2
        assert any("2 new POVs introduced" in issue for issue in result["issues"])


def test_archive_summary_aggregates_cumulative_cold_entries(pg_pool):
    create_project("p_arch")
    life = DataLifecycle("p_arch")
    entries = [{"chapter_id": f"CH_{i:03d}", "n": i} for i in range(1, 26)]
    life.archive_if_needed("Character_Graph", "appearance_log", entries)
    entries2 = [{"chapter_id": f"CH_{i:03d}", "n": i} for i in range(1, 31)]
    life.archive_if_needed("Character_Graph", "appearance_log", entries2)

    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT summary FROM l2_archives WHERE project_id = %s AND module_name = %s AND array_field = %s",
            ("p_arch", "Character_Graph", "appearance_log"),
        ).fetchone()
    assert row is not None
    summary = row["summary"]
    assert summary["count"] == 10
    assert summary["first_entry"] == "CH_001"
    assert summary["last_entry"] == "CH_010"


def test_vector_store_add_empty_and_search_dimension_mismatch(pg_pool):
    create_project("p_vec")
    store = VectorStore("p_vec")
    assert store.add([]) == []
    assert store.count() == 0

    store.add(["hello"])
    wrong = np.ones((1, 3), dtype=np.float32)
    encoder = type("WrongDim", (), {"encode": lambda self, texts: wrong})()
    with patch("ai_novel.memory.vector_store.create_encoder", return_value=encoder):
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.search("hello")


@pytest.mark.parametrize("chapter_count", [0, -5, None])
def test_tension_predict_next_target_handles_non_positive_chapter_count(chapter_count):
    curve = {"volume": 1, "chapter_in_volume": 15, "next_chapter_target": 5}
    curves = [{
        "volume": 1,
        "target_start_tension": 3,
        "target_end_tension": 7,
        "chapter_count": chapter_count,
    }]
    target = TensionTracker._predict_next_target(curve, curves)
    assert target == pytest.approx(5.0)
