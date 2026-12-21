"""Regression tests for review findings #1-#6 (PG-backed)."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from ai_novel.agents.nodes import make_n8_beta, make_n9_critic
from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import BeatSheet, ChapterState, ChapterSummary
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_project, register_pg_users


class ScriptedLLM:
    def __init__(self, responses: list[str] | None = None, default: str = "{}"):
        self.responses = list(responses or [])
        self.default = default
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return self.default

    invoke = __call__


INIT_RESPONSES = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 12}], "seeds": []}',
    '{"protagonist": {"name": "主角甲"}, "supporting": ['
    '{"name": "配角A"}, {"name": "配角B"}, {"name": "配角C"}, {"name": "配角D"}]}',
]

N8_PASS = '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 8, "information_density": 8, "thematic_alignment": 8}}'
N9_PASS = '{"overall_verdict": "Pass", "scores": {"prose_quality": 8}}'


def _stores():
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    return l2, L1Buffer("p1"), L3Builder("p1")


def _init_project() -> tuple[NovelOrchestrator, str]:
    orch = NovelOrchestrator(ScriptedLLM(INIT_RESPONSES))
    pid = orch.init_project("regression novel")
    orch.confirm_project(pid)
    return orch, pid


def _commit(orch: NovelOrchestrator, pid: str, result: dict) -> None:
    with patch("ai_novel.orchestrator.app.L3Builder.index_chapter"):
        orch.final_commit(pid, result)


def _result(chapter_id: str, **extra) -> dict:
    base = {
        "chapter_seq": int(chapter_id.split("_")[-1]),
        "n5_beat_sheet": BeatSheet(chapter_id=chapter_id, structural_role="setup"),
        "n7_prose": "正文。",
        "chapter_summary": ChapterSummary(chapter_id=chapter_id),
        "n3_character_audit": {},
        "n4_narrative_decision": {},
        "n9_critic_report": {},
        "n10_cover_output": {},
    }
    base.update(extra)
    return base


@pytest.mark.parametrize("bad", ["not json at all", "{}", '{"verdict": "Pass|Revise|Reject"}', "[1, 2]"])
def test_n8_unusable_report_fails_closed(pg_pool, bad):
    llm = ScriptedLLM([bad, bad])
    n8 = make_n8_beta(llm, *_stores())
    out = n8(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
    assert out["n8_beta_report"]["verdict"] == "Revise"
    assert out["n8_beta_report"]["review_unavailable"] is True
    assert llm.calls == 2


def test_n9_unusable_report_fails_closed(pg_pool):
    llm = ScriptedLLM(["garbage", "{}"])
    n9 = make_n9_critic(llm, *_stores())
    out = n9(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
    assert out["n9_critic_report"]["overall_verdict"] == "Revise"


def test_reviewer_retry_recovers_valid_report(pg_pool):
    llm = ScriptedLLM(["oops", '```json\n{"verdict": "pass"}\n```'])
    n8 = make_n8_beta(llm, *_stores())
    out = n8(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
    assert out["n8_beta_report"]["verdict"] == "Pass"
    assert llm.calls == 2


def test_empty_llm_output_never_publishes_chapter(pg_pool):
    orch, pid = _init_project()
    orch.llm = ScriptedLLM()
    orch.run_chapter_for_project(pid, 1)
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.status == "suspended"
    assert ChapterRepository().get(pid, 1) is None


def test_build_llm_without_key_refuses_generation():
    from ai_novel.cli import LLMNotConfiguredError, MissingLLM, _build_llm

    llm = _build_llm()
    assert isinstance(llm, MissingLLM)
    with pytest.raises(LLMNotConfiguredError):
        llm("prompt")


def test_build_llm_fake_only_with_explicit_opt_in(monkeypatch):
    from ai_novel.cli import SimpleLLM, _build_llm

    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    assert isinstance(_build_llm(), SimpleLLM)


def test_scheduled_cycle_without_key_publishes_nothing(pg_pool):
    from ai_novel.cli import MissingLLM

    _, pid = _init_project()
    result = TimeSlottedScheduler().run_cycle(MissingLLM())
    assert result["status"] == "error"
    assert ChapterRepository().get(pid, 1) is None


def test_cli_run_without_key_exits_nonzero(pg_pool, monkeypatch):
    from ai_novel import cli

    monkeypatch.setattr("sys.argv", ["ai-novel", "init", "some direction"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_new_characters_get_unique_ids_across_chapters(pg_pool):
    orch, pid = _init_project()
    l2 = L2Store(pid)
    init_nodes = {n["char_id"]: n["name"] for n in l2.read_payload("Character_Graph")["nodes"]}
    assert init_nodes.get("CHAR_D") == "配角D"

    _commit(orch, pid, _result("CH_001", n3_character_audit={
        "new_characters_detected": [{"name": "新人一", "role": "supporting"}]}))
    _commit(orch, pid, _result("CH_002", n3_character_audit={
        "new_characters_detected": [{"name": "新人二", "role": "cameo"},
                                    {"name": "新人一", "role": "supporting"}]}))

    nodes = l2.read_payload("Character_Graph")["nodes"]
    names = [n["name"] for n in nodes]
    ids = [n["char_id"] for n in nodes]
    assert len(ids) == len(set(ids))
    assert {"新人一", "新人二", "配角D"} <= set(names)
    assert names.count("新人一") == 1
    assert next(n for n in nodes if n["char_id"] == "CHAR_D")["name"] == "配角D"


def test_allocate_char_id_skips_used_ids():
    cg = CharacterGraph({})
    cg.get_or_create_node("CHAR_N001", name="x")
    assert cg.allocate_char_id() == "CHAR_N002"


def test_flashback_is_registered_in_timeline(pg_pool):
    orch, pid = _init_project()
    n4 = {"pov_decision": {"flashback_annotation": {
        "enabled": True, "story_time": "十年前", "pov_character": "PROTAG",
        "trigger": "旧照片", "key_revelation": "身世"}}}
    _commit(orch, pid, _result("CH_001", n4_narrative_decision=n4))

    registry = TimelineEngine(pid).load()["flashback_registry"]
    assert len(registry) == 1
    assert registry[0]["present_chapter"] == "CH_001"
    assert registry[0]["key_revelation"] == "身世"


def _set_breathing(pid: str, value: bool) -> None:
    repo = ProjectRepository()
    m = repo.get(pid)
    assert m is not None
    qg = dict(m.quality_gate)
    qg["breathing_time_required"] = value
    repo.upsert(m.model_copy(update={"quality_gate": qg}))


def _breathing(pid: str) -> bool:
    m = ProjectRepository().get(pid)
    return bool((m.quality_gate if m else {}).get("breathing_time_required"))


def test_breathing_flag_cleared_after_commit(pg_pool):
    orch, pid = _init_project()
    _set_breathing(pid, True)

    orch.llm = ScriptedLLM([
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        "prose",
        N8_PASS,
        N9_PASS,
        '{"cover_image_prompt": "x"}',
    ])
    result = orch.run_chapter_for_project(pid, 1)
    assert any("BREATHING" in n for n in result["revise_notes"])
    assert _breathing(pid)

    _commit(orch, pid, result)
    assert not _breathing(pid)


def test_breathing_flag_survives_suspended_chapter(pg_pool):
    orch, pid = _init_project()
    _set_breathing(pid, True)
    orch.llm = ScriptedLLM()
    orch.run_chapter_for_project(pid, 1)
    assert _breathing(pid)


def test_daily_maintenance_keeps_weighted_default_winner(pg_pool):
    orch, pid = _init_project()
    interact = InteractService()
    opts = [
        PlotOption(option_id="opt_a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="opt_b", label="B", title="方案B", description="", hint=""),
    ]
    pc = interact.create_plot_choice(pid, 1, "第一章", "选?", "", opts)
    register_pg_users("u_x1", "u_x2", "u_x3")
    for uid in ("u_x1", "u_x2", "u_x3"):
        interact.vote_plot_choice(uid, pc.choice_id, "opt_b")
    expired = interact.get_plot_choice(pc.choice_id)
    expired.deadline = datetime.now(timezone.utc) - timedelta(minutes=1)
    interact.store.save_plot_choice(expired)

    orch._daily_maintenance()

    closed = interact.get_plot_choice(pc.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == "opt_a"


def test_daily_maintenance_uses_weighted_winner(pg_pool):
    orch, pid = _init_project()
    interact = InteractService()
    opts = [
        PlotOption(option_id="opt_a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="opt_b", label="B", title="方案B", description="", hint=""),
    ]
    pc = interact.create_plot_choice(pid, 1, "第一章", "选?", "", opts, deadline_days=-1)
    with patch.object(NovelOrchestrator, "_resolve_plot_choice", return_value=(True, "opt_b")):
        orch._daily_maintenance()
    assert interact.get_plot_choice(pc.choice_id).winner_option_id == "opt_b"


def test_close_plot_choice_rejects_unknown_winner(pg_pool):
    _, pid = _init_project()
    interact = InteractService()
    opts = [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")]
    pc = interact.create_plot_choice(pid, 1, "t", "q", "", opts)
    with pytest.raises(ValueError):
        interact.close_plot_choice(pc.choice_id, winner_option_id="nope")
