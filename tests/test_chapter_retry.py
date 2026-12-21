"""Chapter retry design: Reject short-circuit, per-attempt revise budget, feedback, circuit breaker."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.factory.chapter_factory import MAX_REVISE_LOOPS, build_chapter_factory
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterState
from ai_novel.orchestrator.app import (
    MAX_CHAPTER_ATTEMPTS,
    NovelOrchestrator,
    evaluate_attempt,
    locate_volume,
)


class RecordingLLM:
    """Returns scripted responses in order and records every prompt."""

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
N8_PASS = '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 8, "information_density": 8, "thematic_alignment": 8}}'
N9_PASS = '{"overall_verdict": "Pass", "scores": {"prose_quality": 8}}'
N10 = '{"cover_image_prompt": "x"}'


def n8_reject(ooc: str) -> str:
    return json.dumps({"verdict": "Reject", "ooc_alert": ooc, "scores": {"logic_consistency": 3}})


def draft(prose: str = "prose") -> list[str]:
    return [N5, N3, N6, prose]


def graph_for(tmp_path, llm):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    return build_chapter_factory(llm, l2, L1Buffer(tmp_path), L3Builder(tmp_path))


def run_graph(tmp_path, llm):
    graph = graph_for(tmp_path, llm)
    return graph.invoke(ChapterState(project_id="p1", chapter_seq=1),
                        config={"configurable": {"thread_id": "t"}})


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}, {"volume": 2, "chapters": 10}, {"volume": 3, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


def new_project(tmp_path) -> tuple[NovelOrchestrator, str]:
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("retry novel")
    orch.confirm_project(pid)
    return orch, pid


def manifest(tmp_path, pid) -> dict:
    return json.loads((Path(tmp_path) / pid / "manifest.json").read_text(encoding="utf-8"))


# ── graph routing ──────────────────────────────────────────────────────────

def test_n8_reject_skips_n9_and_n10(tmp_path):
    llm = RecordingLLM([N4, *draft(), n8_reject("x"), N9_PASS, N10])
    result = run_graph(tmp_path, llm)
    assert result["n8_beta_report"]["verdict"] == "Reject"
    assert result["n9_critic_report"] == {} and result["n10_cover_output"] == {}
    assert len(llm.prompts) == 6  # N4 N5 N3 N6 N7 N8


def test_n9_reject_skips_n10(tmp_path):
    llm = RecordingLLM([N4, *draft(), N8_PASS, '{"overall_verdict": "Reject"}', N10])
    result = run_graph(tmp_path, llm)
    assert result["n9_critic_report"]["overall_verdict"] == "Reject"
    assert result["n10_cover_output"] == {}
    assert len(llm.prompts) == 7


def test_unavailable_review_ends_attempt_without_rewrite(tmp_path):
    llm = RecordingLLM([N4, *draft(), "garbage", "garbage"])
    result = run_graph(tmp_path, llm)
    assert result["n8_beta_report"]["review_unavailable"] is True
    assert result["revise_loop_count"] == 0  # did not loop back to N5
    assert len(llm.prompts) == 7  # N4..N7 + N8 + one N8 retry


def test_n9_revise_loops_back_within_budget(tmp_path):
    n9_revise = '{"overall_verdict": "Revise", "theme_re_anchor指令": "anchor"}'
    llm = RecordingLLM([N4, *draft("v1"), N8_PASS, n9_revise, *draft("v2"), N8_PASS, N9_PASS, N10])
    result = run_graph(tmp_path, llm)
    assert result["n7_prose"] == "v2"
    assert result["revise_loop_count"] == 1
    assert result["n10_cover_output"]["cover_image_prompt"] == "x"


def test_revise_budget_constant():
    assert MAX_REVISE_LOOPS == 2
    assert MAX_CHAPTER_ATTEMPTS == 3


# ── orchestrator attempts ─────────────────────────────────────────────────

def test_feedback_carries_only_previous_attempt(tmp_path):
    orch, pid = new_project(tmp_path)
    orch.llm = llm = RecordingLLM(
        [N4, *draft(), n8_reject("OOC-ALPHA")]
        + [N4, *draft(), n8_reject("OOC-BETA")]
        + [N4, *draft("final"), N8_PASS, N9_PASS, N10]
    )
    result = orch.run_chapter_for_project(pid, 1)
    assert result["n7_prose"] == "final"

    # Each failed attempt is 6 calls (N4..N8), so attempts start at prompts 0, 6, 12.
    attempt_n4 = [llm.prompts[0], llm.prompts[6], llm.prompts[12]]
    assert "OOC-ALPHA" not in attempt_n4[0]
    assert "OOC-ALPHA" in attempt_n4[1]
    assert "OOC-BETA" in attempt_n4[2] and "OOC-ALPHA" not in attempt_n4[2]


def test_circuit_breaker_records_failures(tmp_path):
    orch, pid = new_project(tmp_path)
    orch.llm = RecordingLLM([N4, *draft(), n8_reject("A")] * MAX_CHAPTER_ATTEMPTS)
    orch.run_chapter_for_project(pid, 1)
    qg = manifest(tmp_path, pid)["quality_gate"]
    assert manifest(tmp_path, pid)["status"] == "suspended"
    assert qg["last_reject_count"] == 3
    assert qg["last_failure_kind"] == "quality"
    assert [f["attempt"] for f in qg["failed_attempts"]] == [1, 2, 3]
    assert any("A" in r for r in qg["failed_attempts"][0]["reasons"])


def test_circuit_breaker_flags_review_unavailable(tmp_path):
    orch, pid = new_project(tmp_path)
    orch.llm = RecordingLLM()  # everything "{}" -> reviews unusable
    orch.run_chapter_for_project(pid, 1)
    qg = manifest(tmp_path, pid)["quality_gate"]
    assert qg["last_failure_kind"] == "review_unavailable"


def test_n9_pass_with_many_low_scores_fails():
    result = {
        "n7_prose": "正文",
        "n8_beta_report": {"verdict": "Pass"},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {"a": 5, "b": 4, "c": 3, "d": 9}},
    }
    out = evaluate_attempt(result)
    assert out["passed"] is False and out["reviewer"] == "N9" and out["kind"] == "quality"


# ── volume location (task 4) ───────────────────────────────────────────────

VOLS = [{"volume": 1, "chapters": 10}, {"volume": 2, "chapters": 10}, {"volume": 3, "chapters": 10}]


@pytest.mark.parametrize("seq,expected", [
    (1, (1, 1)), (10, (1, 10)), (11, (2, 1)), (13, (2, 3)), (30, (3, 10)), (35, (3, 15)),
])
def test_locate_volume(seq, expected):
    assert locate_volume(VOLS, seq) == expected


def test_locate_volume_handles_missing_structure():
    assert locate_volume(None, 7) == (1, 7)
    assert locate_volume([{"volume": 2, "chapters": 5}, {"volume": 1, "chapters": 5}], 6) == (2, 1)


def test_convergence_check_receives_volume_position(tmp_path):
    orch, pid = new_project(tmp_path)
    manifest_path = Path(tmp_path) / pid / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["progress"]["current_chapter"] = 12
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    orch.llm = RecordingLLM([N4, *draft(), N8_PASS, N9_PASS, N10])
    with patch("ai_novel.memory.seed_manager.SeedManager.convergence_check",
               return_value={"gate": "PASS"}) as check:
        orch.run_chapter_for_project(pid, 13)
    check.assert_called_once_with(2, 3)
