"""Regression tests for review findings #1-#6 (2026-11-30 project review)."""
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.agents.nodes import make_n8_beta, make_n9_critic
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import (
    BeatSheet,
    ChapterState,
    ChapterSummary,
    ProjectManifest,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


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
    # Four supporting characters -> init allocates CHAR_A..CHAR_D
    '{"protagonist": {"name": "主角甲"}, "supporting": ['
    '{"name": "配角A"}, {"name": "配角B"}, {"name": "配角C"}, {"name": "配角D"}]}',
]

N8_PASS = '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 8, "information_density": 8, "thematic_alignment": 8}}'
N9_PASS = '{"overall_verdict": "Pass", "scores": {"prose_quality": 8}}'


def _stores(tmp: str):
    l2 = L2Store(tmp)
    l2.init_defaults("p1")
    return l2, L1Buffer(tmp), L3Builder(tmp)


def _init_project(tmp: str) -> tuple[NovelOrchestrator, str]:
    orch = NovelOrchestrator(tmp, ScriptedLLM(INIT_RESPONSES))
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


# ── #1 QA reviewers fail closed ─────────────────────────────────────────────

@pytest.mark.parametrize("bad", ["not json at all", "{}", '{"verdict": "Pass|Revise|Reject"}', "[1, 2]"])
def test_n8_unusable_report_fails_closed(bad):
    with tempfile.TemporaryDirectory() as tmp:
        llm = ScriptedLLM([bad, bad])
        n8 = make_n8_beta(llm, *_stores(tmp))
        out = n8(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
        assert out["n8_beta_report"]["verdict"] == "Revise"
        assert out["n8_beta_report"]["review_unavailable"] is True
        assert llm.calls == 2  # one retry before failing closed


def test_n9_unusable_report_fails_closed():
    with tempfile.TemporaryDirectory() as tmp:
        llm = ScriptedLLM(["garbage", "{}"])
        n9 = make_n9_critic(llm, *_stores(tmp))
        out = n9(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
        assert out["n9_critic_report"]["overall_verdict"] == "Revise"


def test_reviewer_retry_recovers_valid_report():
    with tempfile.TemporaryDirectory() as tmp:
        llm = ScriptedLLM(["oops", '```json\n{"verdict": "pass"}\n```'])
        n8 = make_n8_beta(llm, *_stores(tmp))
        out = n8(ChapterState(project_id="p1", chapter_seq=1, n7_prose="x"))
        assert out["n8_beta_report"]["verdict"] == "Pass"  # normalized casing
        assert llm.calls == 2


def test_empty_llm_output_never_publishes_chapter():
    """An LLM that only returns '{}' must trip the circuit breaker, not pass QA."""
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        orch.llm = ScriptedLLM()  # always "{}"
        orch.run_chapter_for_project(pid, 1)
        manifest = ProjectManifest.model_validate_json((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest.status == "suspended"
        assert not (Path(tmp) / pid / "chapters" / "CH_001.md").exists()


# ── #2 no API key → no generation ───────────────────────────────────────────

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


def test_scheduled_cycle_without_key_publishes_nothing():
    from ai_novel.cli import MissingLLM

    with tempfile.TemporaryDirectory() as tmp:
        _, pid = _init_project(tmp)
        result = TimeSlottedScheduler(tmp).run_cycle(MissingLLM())
        assert result["status"] == "error"
        assert not (Path(tmp) / pid / "chapters" / "CH_001.md").exists()


def test_cli_run_without_key_exits_nonzero(monkeypatch, tmp_path):
    from ai_novel import cli

    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["ai-novel", "init", "some direction"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


# ── #3 runtime character IDs never collide ──────────────────────────────────

def test_new_characters_get_unique_ids_across_chapters():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        l2 = L2Store(Path(tmp) / pid)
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
        assert names.count("新人一") == 1  # re-detected name is not duplicated
        assert next(n for n in nodes if n["char_id"] == "CHAR_D")["name"] == "配角D"


def test_allocate_char_id_skips_used_ids():
    cg = CharacterGraph({})
    cg.get_or_create_node("CHAR_N001", name="x")
    assert cg.allocate_char_id() == "CHAR_N002"


# ── #4 flashbacks are registered ────────────────────────────────────────────

def test_flashback_is_registered_in_timeline():
    from ai_novel.memory.timeline_engine import TimelineEngine

    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        n4 = {"pov_decision": {"flashback_annotation": {
            "enabled": True, "story_time": "十年前", "pov_character": "PROTAG",
            "trigger": "旧照片", "key_revelation": "身世"}}}
        _commit(orch, pid, _result("CH_001", n4_narrative_decision=n4))

        registry = TimelineEngine(Path(tmp) / pid).load()["flashback_registry"]
        assert len(registry) == 1
        assert registry[0]["present_chapter"] == "CH_001"
        assert registry[0]["key_revelation"] == "身世"


# ── #5 breathing flag is consumed once the chapter is committed ─────────────

def _set_breathing(project_dir: Path, value: bool) -> None:
    path = project_dir / "manifest.json"
    m = ProjectManifest.model_validate_json(path.read_text(encoding="utf-8"))
    m.quality_gate["breathing_time_required"] = value
    path.write_text(m.model_dump_json(indent=2), encoding="utf-8")


def _breathing(project_dir: Path) -> bool:
    m = ProjectManifest.model_validate_json((project_dir / "manifest.json").read_text(encoding="utf-8"))
    return bool(m.quality_gate.get("breathing_time_required"))


def test_breathing_flag_cleared_after_commit():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        pdir = Path(tmp) / pid
        _set_breathing(pdir, True)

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
        assert _breathing(pdir)  # not cleared until the chapter is committed

        _commit(orch, pid, result)
        assert not _breathing(pdir)


def test_breathing_flag_survives_suspended_chapter():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        pdir = Path(tmp) / pid
        _set_breathing(pdir, True)
        orch.llm = ScriptedLLM()  # unusable reviews -> circuit breaker
        orch.run_chapter_for_project(pid, 1)
        assert _breathing(pdir)


# ── #6 weighted-vote winner is not overwritten by raw counts ────────────────

def test_daily_maintenance_keeps_weighted_default_winner():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        interact = InteractService(Path(tmp) / pid)
        opts = [
            PlotOption(option_id="opt_a", label="A", title="方案A", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="方案B", description="", hint=""),
        ]
        pc = interact.create_plot_choice(pid, 1, "第一章", "选?", "", opts)
        # Raw majority for B, but voters have no reading progress -> weighted vote ineffective
        from tests.conftest import register_users
        register_users(Path(tmp) / pid, "u_x1", "u_x2", "u_x3")
        for uid in ("u_x1", "u_x2", "u_x3"):
            interact.vote_plot_choice(uid, pc.choice_id, "opt_b")
        expired = interact.get_plot_choice(pc.choice_id)
        expired.deadline = datetime.now(timezone.utc) - timedelta(minutes=1)
        interact.store.save_plot_choice(expired)

        orch._daily_maintenance()

        closed = interact.get_plot_choice(pc.choice_id)
        assert closed.status == "resolved"
        assert closed.winner_option_id == "opt_a"


def test_daily_maintenance_uses_weighted_winner():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        interact = InteractService(Path(tmp) / pid)
        opts = [
            PlotOption(option_id="opt_a", label="A", title="方案A", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="方案B", description="", hint=""),
        ]
        pc = interact.create_plot_choice(pid, 1, "第一章", "选?", "", opts, deadline_days=-1)
        with patch.object(NovelOrchestrator, "_resolve_plot_choice", return_value=(True, "opt_b")):
            orch._daily_maintenance()
        assert interact.get_plot_choice(pc.choice_id).winner_option_id == "opt_b"


def test_close_plot_choice_rejects_unknown_winner():
    with tempfile.TemporaryDirectory() as tmp:
        orch, pid = _init_project(tmp)
        interact = InteractService(Path(tmp) / pid)
        opts = [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")]
        pc = interact.create_plot_choice(pid, 1, "t", "q", "", opts)
        with pytest.raises(ValueError):
            interact.close_plot_choice(pc.choice_id, winner_option_id="nope")
