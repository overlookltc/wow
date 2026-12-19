"""Per-volume convergence gates generated from a template."""
import json
from pathlib import Path

import pytest

from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.seed_manager import SeedManager, build_volume_gates
from ai_novel.orchestrator.app import NovelOrchestrator


def vols(*sizes):
    return [{"volume": i + 1, "chapters": n} for i, n in enumerate(sizes)]


def targets(gates):
    return [g["minimum_seed_advancement"]["main_seeds_advanced_to"] for g in gates]


def ratios(gates):
    return [g["minimum_seed_advancement"]["min_resolved_ratio"] for g in gates]


# ── template ──────────────────────────────────────────────────────────────

def test_three_volume_template():
    gates = build_volume_gates(vols(30, 30, 30))
    assert targets(gates) == ["confirmed", "climax", "resolved"]
    assert ratios(gates) == [0.2, 0.4, 0.8]
    assert [g["volume"] for g in gates] == [1, 2, 3]
    assert all(g["end_chapter"] == 30 and g["check_from_chapter"] == 25 for g in gates)


@pytest.mark.parametrize("sizes,expected", [
    ((10,), ["resolved"]),
    ((10, 10), ["confirmed", "resolved"]),
    ((10, 10, 10, 10), ["confirmed", "advanced", "climax", "resolved"]),
    ((10,) * 5, ["confirmed", "advanced", "advanced", "climax", "resolved"]),
])
def test_targets_scale_with_volume_count(sizes, expected):
    assert targets(build_volume_gates(vols(*sizes))) == expected


def test_short_volume_checks_at_least_last_chapter():
    (gate,) = build_volume_gates(vols(3))
    assert gate["check_from_chapter"] == 3


def test_empty_or_zero_chapter_volumes_are_skipped():
    assert build_volume_gates(None) == []
    gates = build_volume_gates([{"volume": 1, "chapters": 0}, {"volume": 2, "chapters": 10}])
    assert [g["volume"] for g in gates] == [2]


# ── check semantics ────────────────────────────────────────────────────────

def seeded(main_statuses, extra_resolved=0):
    sm = SeedManager()
    for i, status in enumerate(main_statuses):
        sm.plant_seed(f"M{i}", f"main{i}", seed_type="main", chapter="CH_001")
        sm.get_seed(f"M{i}").status = status
    for j in range(extra_resolved):
        sm.plant_seed(f"S{j}", f"sub{j}", seed_type="sub_line", chapter="CH_001")
        sm.get_seed(f"S{j}").status = "resolved"
    sm.convergence_protocol.per_volume_gates = build_volume_gates(vols(10, 10, 10))
    return sm


def test_gate_silent_before_check_window():
    sm = seeded(["planted"] * 3)
    assert sm.convergence_check(1, 8)["gate"] == "PASS"
    assert sm.convergence_check(1, 9)["gate"] == "FAIL"


def test_gate_looks_up_by_volume_number():
    # 4 seeds, 1 resolved: vol 1 (confirmed, >=20% resolved) passes; vol 2 needs "climax".
    sm = seeded(["confirmed"] * 3, extra_resolved=1)
    assert sm.convergence_check(1, 10)["gate"] == "PASS"
    assert sm.convergence_check(2, 10)["gate"] == "FAIL"


def test_resolved_ratio_uses_current_seed_count():
    # vol 1 needs ceil(0.2 * total) resolved; main seeds already at "confirmed"
    sm = seeded(["confirmed"] * 2, extra_resolved=1)  # total 3 -> need 1
    assert sm.convergence_check(1, 10)["gate"] == "PASS"
    for k in range(7):  # pool grows to 10 seeds -> need 2 resolved
        sm.plant_seed(f"N{k}", f"new{k}", seed_type="sub_line", chapter="CH_005")
    result = sm.convergence_check(1, 10)
    assert result["gate"] == "FAIL" and "1已回收" in result["message"]


def test_legacy_positional_gates_still_work():
    sm = SeedManager()
    sm.plant_seed("SED_001", "主线", seed_type="main", chapter="CH_001")
    sm.convergence_protocol.per_volume_gates = [{"end_chapter": 30,
                                                 "minimum_seed_advancement": {"main_seeds_advanced_to": "confirmed"}}]
    assert sm.convergence_check(1, 30)["gate"] == "FAIL"


# ── wiring ────────────────────────────────────────────────────────────────

class RecordingLLM:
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
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}, {"volume": 2, "chapters": 10}, '
    '{"volume": 3, "chapters": 10}], "seeds": ["主线一", "主线二", "主线三"]}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


@pytest.fixture
def project(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("gate novel")
    orch.confirm_project(pid)
    return orch, pid, tmp_path / pid


def test_init_writes_template_gates(project):
    _, _, pdir = project
    gates = L2Store(pdir).read_payload("Story_Graph")["seed_pool"]["convergence_protocol"]["per_volume_gates"]
    assert targets(gates) == ["confirmed", "climax", "resolved"]
    assert all(g["source"] == "template" for g in gates)


def _first_n4_prompt(orch, pid, chapter_seq):
    manifest_path = Path(orch.workspace) / pid / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data.setdefault("progress", {})["current_chapter"] = chapter_seq - 1
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    orch.llm = llm = RecordingLLM()
    orch.run_chapter_for_project(pid, chapter_seq)
    return llm.prompts[0]


def test_unconverged_seeds_reach_n4_inside_check_window(project):
    orch, pid, _ = project
    assert "CONVERGENCE FAIL" not in _first_n4_prompt(orch, pid, 8)  # vol 1, before window
    assert "CONVERGENCE FAIL" in _first_n4_prompt(orch, pid, 9)      # vol 1, last 20%


def test_projects_without_gates_get_template_on_the_fly(project):
    orch, pid, pdir = project
    l2 = L2Store(pdir)
    doc = l2.read("Story_Graph")
    doc.payload["seed_pool"]["convergence_protocol"]["per_volume_gates"] = []
    l2.write(doc)
    assert "CONVERGENCE FAIL" in _first_n4_prompt(orch, pid, 19)  # vol 2, ch 9
