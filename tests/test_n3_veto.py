"""N3 character veto: sends the beats back to N5, shares the revise budget,
and an unresolved veto fails the attempt."""
import pytest

from ai_novel.agents.nodes import character_veto, veto_reason
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterState, ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt


class RecordingLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


N4 = '{"branch_type": "conservative"}'
N5 = '{"chapter_id": "CH_001", "structural_role": "setup"}'
VETO = '{"veto_power_exercised": true, "vetoed_beats": [{"beat": "主角背叛挚友", "reason": "违背 primal_drive"}], "corrected_beat": "主角犹豫后拒绝"}'
OK = '{"consistency_score": 9, "veto_power_exercised": false, "vetoed_beats": []}'
N6 = '{"scenes": []}'
PASS8 = '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 8, "information_density": 8, "thematic_alignment": 8}}'
REVISE8 = '{"verdict": "Revise", "revision_notes": "节奏太慢"}'
PASS9 = '{"overall_verdict": "Pass"}'
N10 = '{"cover_image_prompt": "c"}'


def run_graph(tmp_path, responses):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    llm = RecordingLLM(responses)
    graph = build_chapter_factory(llm, l2, L1Buffer(tmp_path), L3Builder(tmp_path))
    result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config={"configurable": {"thread_id": "t"}})
    return result, llm


# ── detection ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("audit,expected", [
    ({"veto_power_exercised": True}, True),
    ({"veto_power_exercised": "true"}, True),
    ({"veto_power_exercised": False, "vetoed_beats": ["x"]}, True),  # flashback rule lists beats only
    ({"veto_power_exercised": False, "vetoed_beats": []}, False),
    ({"veto_power_exercised": "false"}, False),
    ({}, False),
])
def test_character_veto_detection(audit, expected):
    assert character_veto(audit) is expected


def test_veto_reason_lists_beats_and_correction():
    import json
    reason = veto_reason(json.loads(VETO))
    assert "主角背叛挚友" in reason and "违背 primal_drive" in reason and "主角犹豫后拒绝" in reason
    assert veto_reason({"veto_power_exercised": True})  # never empty


# ── graph routing ─────────────────────────────────────────────────────────

def test_veto_sends_beats_back_to_n5_with_reason(tmp_path):
    result, llm = run_graph(tmp_path, [N4, N5, VETO, N5, OK, N6, "正文", PASS8, PASS9, N10])
    assert result["n7_prose"] == "正文" and result["revise_loop_count"] == 1
    second_n5_prompt = llm.prompts[3]
    assert "CharacterVeto" in second_n5_prompt and "主角背叛挚友" in second_n5_prompt
    assert "CharacterVeto" not in llm.prompts[1]
    assert evaluate_attempt(result) == {"passed": True}


def test_unresolved_veto_ends_attempt_without_writing(tmp_path):
    result, llm = run_graph(tmp_path, [N4, N5, VETO, N5, VETO, N5, VETO, "不该被调用"])
    assert len(llm.prompts) == 7  # N6/N7/N8 never ran
    assert result["n7_prose"] == ""
    outcome = evaluate_attempt(result)
    assert (outcome["passed"], outcome["reviewer"], outcome["verdict"], outcome["kind"]) == (False, "N3", "Veto", "quality")
    assert "主角背叛挚友" in outcome["reasons"][0]


def test_veto_shares_budget_with_n8_revise(tmp_path):
    # N8 Revise uses loop 1, the first veto loop 2; the second veto exceeds the budget.
    result, llm = run_graph(tmp_path, [N4, N5, OK, N6, "初稿", REVISE8, N5, VETO, N5, VETO, "不该被调用"])
    assert len(llm.prompts) == 10
    assert evaluate_attempt(result)["reviewer"] == "N3"


def test_fallback_audit_never_vetoes(tmp_path):
    result, _ = run_graph(tmp_path, [N4, N5, "无法解析", N6, "正文", PASS8, PASS9, N10])
    assert result["fallbacks"] == {"N3": "unparseable output"}
    outcome = evaluate_attempt(result)
    assert outcome["passed"] is False
    assert outcome["reviewer"] == "fallback"


# ── orchestrator ──────────────────────────────────────────────────────────

INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


def test_persistent_veto_trips_circuit_breaker(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("veto novel")
    orch.confirm_project(pid)
    orch.llm = RecordingLLM([N4, N5, VETO, N5, VETO, N5, VETO] * 3)
    orch.run_chapter_for_project(pid, 1)

    manifest = ProjectManifest.model_validate_json((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.status == "suspended"
    failed = manifest.quality_gate["failed_attempts"]
    assert len(failed) == 3 and all(f["reviewer"] == "N3" for f in failed)
    assert manifest.quality_gate["last_failure_kind"] == "quality"


def test_veto_reason_feeds_next_attempt(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("veto retry novel")
    orch.confirm_project(pid)
    orch.llm = llm = RecordingLLM([N4, N5, VETO, N5, VETO, N5, VETO,
                                   N4, N5, OK, N6, "正文", PASS8, PASS9, N10])
    result = orch.run_chapter_for_project(pid, 1)
    assert result["n7_prose"] == "正文"
    second_attempt_n4 = llm.prompts[7]
    assert "主角背叛挚友" in second_attempt_n4
