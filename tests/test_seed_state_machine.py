from ai_novel.memory.seed_manager import SeedManager
from ai_novel.models import SeedOperation


class TestSeedManager:
    def test_plant_and_retrieve(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "精灵剑诅咒", seed_type="main", priority="A", chapter="CH_003")
        seed = sm.get_seed("SED_001")
        assert seed.title == "精灵剑诅咒"
        assert seed.status == "planted"
        assert seed.type == "main"

    def test_apply_operation(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "诅咒", chapter="CH_003")
        op = SeedOperation(seed_id="SED_001", new_status="advanced", reason="推进", chapter="CH_028")
        assert sm.apply_operation(op)
        seed = sm.get_seed("SED_001")
        assert seed.status == "advanced"
        assert seed.last_advanced == "CH_028"
        assert len(seed.status_history) == 1
        assert seed.status_history[0]["from"] == "planted"
        assert seed.status_history[0]["to"] == "advanced"

    def test_apply_operations_batch(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "诅咒", chapter="CH_003")
        sm.plant_seed("SED_002", "秘密", chapter="CH_005")
        ops = [
            {"seed_id": "SED_001", "new_status": "foreshadowed", "reason": "暗示"},
            {"seed_id": "SED_002", "new_status": "advanced", "reason": "推进"},
        ]
        count = sm.apply_operations(ops, "CH_010")
        assert count == 2
        assert sm.get_seed("SED_001").status == "foreshadowed"
        assert sm.get_seed("SED_002").status == "advanced"

    def test_resolve_seed(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "诅咒", chapter="CH_003")
        sm.apply_operation(SeedOperation(seed_id="SED_001", new_status="resolved", reason="回收", chapter="CH_050"))
        seed = sm.get_seed("SED_001")
        assert seed.status == "resolved"
        assert seed.resolution_chapter == "CH_050"

    def test_dormancy_increment(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "诅咒", seed_type="main", chapter="CH_003")
        for _ in range(6):
            sm.increment_dormancy()
        seed = sm.get_seed("SED_001")
        assert seed.dormancy_counter >= 6
        assert seed.recovery is not None

    def test_convergence_check_pass(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "主线种子", seed_type="main", chapter="CH_001")
        sm.get_seed("SED_001").status = "advanced"
        sm.convergence_protocol.per_volume_gates = [{
            "end_chapter": 30,
            "minimum_seed_advancement": {
                "main_seeds_advanced_to": "confirmed",
            },
        }]
        result = sm.convergence_check(1, 30)
        assert result["gate"] == "PASS"

    def test_convergence_check_fail(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "主线种子", seed_type="main", chapter="CH_001")
        sm.convergence_protocol.per_volume_gates = [{
            "end_chapter": 30,
            "minimum_seed_advancement": {
                "main_seeds_advanced_to": "confirmed",
            },
        }]
        result = sm.convergence_check(1, 30)
        assert result["gate"] == "FAIL"

    def test_compute_health(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "种子1", seed_type="main", chapter="CH_001")
        sm.plant_seed("SED_002", "种子2", seed_type="main", chapter="CH_002")
        sm.get_seed("SED_001").status = "resolved"
        sm.compute_health()
        assert sm.health.total_seeds == 2
        assert sm.health.resolved == 1
        assert sm.health.active == 1

    def test_roundtrip(self):
        sm = SeedManager()
        sm.plant_seed("SED_001", "诅咒", seed_type="main", chapter="CH_003")
        sm.compute_health()
        payload = sm.to_payload()
        sm2 = SeedManager(payload)
        assert len(sm2.seeds) == 1
        assert sm2.health.total_seeds == 1
