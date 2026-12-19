import tempfile
from pathlib import Path

from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.models import ChapterState, BeatSheet
from ai_novel.interact.service import InteractService
from ai_novel.interact.models import PlotOption


class FakeLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.i = 0

    def invoke(self, prompt: str) -> str:
        if self.i < len(self.responses):
            r = self.responses[self.i]
            self.i += 1
            return r
        return "{}"

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def test_apply_reader_decisions_injects_previous_choice():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        # Create a resolved plot choice for chapter 1
        interact = InteractService(Path(tmp) / pid)
        opts = [
            PlotOption(option_id="a", label="A", title="方案A", description="", hint="→ A分支"),
            PlotOption(option_id="b", label="B", title="方案B", description="", hint="→ B分支"),
        ]
        pc = interact.create_plot_choice(pid, 1, "第一章", "选什么？", "", opts)
        from tests.conftest import register_users
        register_users(Path(tmp) / pid, "u1")
        interact.vote_plot_choice("u1", pc.choice_id, "a")
        interact.close_plot_choice(pc.choice_id)

        state = ChapterState(project_id=pid, chapter_seq=2)
        orch._apply_reader_decisions(pid, 2, state)

        ctx = state.n4_narrative_decision.get("reader_context", {})
        assert "previous_choice" in ctx
        assert ctx["previous_choice"]["question"] == "选什么？"
        assert ctx["previous_choice"]["winner"] == "方案A"
        assert ctx["previous_choice"]["hint"] == "→ A分支"


def test_apply_reader_decisions_skips_first_chapter():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        state = ChapterState(project_id=pid, chapter_seq=1)
        state.n4_narrative_decision["existing"] = True
        orch._apply_reader_decisions(pid, 1, state)
        assert state.n4_narrative_decision == {"existing": True}


def test_apply_reader_decisions_no_previous_choice():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        state = ChapterState(project_id=pid, chapter_seq=2)
        orch._apply_reader_decisions(pid, 2, state)
        assert "reader_context" not in state.n4_narrative_decision


def test_auto_create_interactions_from_beat_sheet():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        beat = BeatSheet(
            chapter_id="CH_002",
            structural_role="development",
            has_plot_choice=True,
            plot_choice_hint="关键抉择",
        )
        state = ChapterState(project_id=pid, chapter_seq=2, n5_beat_sheet=beat)
        orch._auto_create_interactions(pid, 2, state)

        interact = InteractService(Path(tmp) / pid)
        choices = interact.list_plot_choices(pid)
        assert len(choices) == 1
        assert choices[0].chapter_seq == 2
        assert choices[0].question == "关键抉择"


def test_auto_create_interactions_skips_no_plot_choice():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        beat = BeatSheet(chapter_id="CH_001", structural_role="setup", has_plot_choice=False)
        state = ChapterState(project_id=pid, chapter_seq=1, n5_beat_sheet=beat)
        orch._auto_create_interactions(pid, 1, state)

        interact = InteractService(Path(tmp) / pid)
        choices = interact.list_plot_choices(pid)
        assert len(choices) == 0


def test_auto_create_interactions_skips_none_beat_sheet():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        state = ChapterState(project_id=pid, chapter_seq=1)
        orch._auto_create_interactions(pid, 1, state)

        interact = InteractService(Path(tmp) / pid)
        choices = interact.list_plot_choices(pid)
        assert len(choices) == 0


def test_scheduled_run_commits_without_static_api_export():
    init_responses = ["{}"] * 4
    responses = init_responses + [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Scheduled prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM()
        llm.responses = responses
        llm.i = 0
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("scheduled novel")
        orch.confirm_project(pid)

        result = orch.run_single_cycle()
        assert result["status"] == "generated"
        assert (Path(tmp) / pid / "chapters" / "CH_001.md").exists()
        assert not (Path(tmp) / pid / "api").exists()


def test_daily_maintenance_closes_expired_choices():
    with tempfile.TemporaryDirectory() as tmp:
        orch = NovelOrchestrator(tmp, FakeLLM())
        pid = orch.init_project("test")
        interact = InteractService(Path(tmp) / pid)
        opts = [
            PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
            PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
        ]
        pc = interact.create_plot_choice(pid, 1, "第一章", "过期？", "", opts, deadline_days=-1)
        assert pc.status == "active"

        orch._daily_maintenance()

        closed = interact.get_plot_choice(pc.choice_id)
        assert closed is not None
        assert closed.status == "resolved"
