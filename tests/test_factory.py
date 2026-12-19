import tempfile

from ai_novel.agents.nodes import make_n3_character, make_n4_narrative, make_n5_plot, make_n6_dialog, make_n7_editor
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.agents.prompts import get_prompt
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterState


def test_get_prompt_existing():
    p = get_prompt("plot-architect")
    assert "Plot Architect" in p


def test_get_prompt_missing():
    p = get_prompt("unknown")
    assert "helpful assistant" in p


def test_n4_narrative(mock_llm):
    mock_llm.responses = ['{"branch_type": "radical"}']
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Builder(tmp)
        n4 = make_n4_narrative(mock_llm, l2, l1, l3)
        state = ChapterState(project_id="p1", chapter_seq=1)
        result = n4(state)
        assert result["n4_narrative_decision"]["branch_type"] == "radical"


def test_n5_plot(mock_llm):
    mock_llm.responses = [
        '{"chapter_id": "CH_001", "structural_role": "inciting_incident", "atomic_beats": [{"beat_id":"b1","action":"enter","function":"setup"}], "state_deltas": {}, "estimated_word_count": 2100}'
    ]
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Builder(tmp)
        n5 = make_n5_plot(mock_llm, l2, l1, l3)
        state = ChapterState(project_id="p1", chapter_seq=1, n4_narrative_decision={"branch": "a"})
        result = n5(state)
        assert result["n5_beat_sheet"].chapter_id == "CH_001"
        assert result["n5_beat_sheet"].estimated_word_count == 2100


def test_n3_character(mock_llm):
    mock_llm.responses = ['{"consistency_score": 9}']
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        n3 = make_n3_character(mock_llm, l2, l1, l3)
        from ai_novel.models import BeatSheet
        state = ChapterState(project_id="p1", chapter_seq=1, n5_beat_sheet=BeatSheet(chapter_id="CH_001", structural_role="setup", atomic_beats=[]))
        result = n3(state)
        assert result["n3_character_audit"]["consistency_score"] == 9


def test_n6_dialog(mock_llm):
    mock_llm.responses = ['{"scenes": [{"speaker":"A","line":"Hello"}]}']
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        n6 = make_n6_dialog(mock_llm, l2, l1, l3)
        from ai_novel.models import BeatSheet
        state = ChapterState(project_id="p1", chapter_seq=1, n5_beat_sheet=BeatSheet(chapter_id="CH_001", structural_role="setup", atomic_beats=[]))
        result = n6(state)
        assert result["n6_dialog_scene"]["scenes"][0]["speaker"] == "A"


def test_n7_editor(mock_llm):
    mock_llm.responses = ["It was a dark and stormy night."]
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        n7 = make_n7_editor(mock_llm, l2, l1, l3)
        from ai_novel.models import BeatSheet
        state = ChapterState(project_id="p1", chapter_seq=1, n5_beat_sheet=BeatSheet(chapter_id="CH_001", structural_role="setup", atomic_beats=[]))
        result = n7(state)
        assert "dark and stormy" in result["n7_prose"]


def test_chapter_factory_pass(mock_llm):
    mock_llm.responses = [
        '{"branch_type": "conservative"}',  # n4
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',  # n5
        '{"consistency_score": 9}',  # n3
        '{"scenes": []}',  # n6
        'The quick brown fox jumps over the lazy dog.',  # n7
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',  # n8
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',  # n9
    ]
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        graph = build_chapter_factory(mock_llm, l2, l1, l3)
        config = {"configurable": {"thread_id": "test-1"}}
        result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config=config)  # type: ignore[arg-type]
        assert result["n7_prose"] == "The quick brown fox jumps over the lazy dog."


def test_chapter_factory_n8_reject(mock_llm):
    mock_llm.responses = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Bad prose.',
        '{"verdict": "Reject", "scores": {"logic_consistency": 5, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        graph = build_chapter_factory(mock_llm, l2, l1, l3)
        config = {"configurable": {"thread_id": "test-2"}}
        result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config=config)  # type: ignore[arg-type]
        assert result["n8_beta_report"]["verdict"] == "Reject"
        assert result["n7_prose"] == "Bad prose."


def test_factory_stops_after_bounded_revise_loops(mock_llm):
    """N8 keeps saying Revise: 2 loops back to N5 are allowed, then the attempt ends without N9/N10."""
    def unit(prose: str, note: str) -> list[str]:
        return [
            '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
            '{"consistency_score": 9}',
            '{"scenes": []}',
            prose,
            '{"verdict": "Revise", "scores": {"logic_consistency": 8}, "revision_notes": "%s"}' % note,
        ]
    mock_llm.responses = (['{"branch_type": "conservative"}']
                          + unit("Prose 1.", "fix pacing") + unit("Prose 2.", "fix tone") + unit("Prose 3.", "fix hook"))
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp); l2.init_defaults("p1")
        l1 = L1Buffer(tmp); l3 = L3Builder(tmp)
        graph = build_chapter_factory(mock_llm, l2, l1, l3)
        config = {"configurable": {"thread_id": "test-revise-bound"}}
        result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config=config)
        assert result["revise_loop_count"] == 3  # third Revise exceeds MAX_REVISE_LOOPS=2
        assert result["n8_beta_report"]["verdict"] == "Revise"
        assert result["n7_prose"] == "Prose 3."
        assert result["n9_critic_report"] == {}  # N9 skipped
        assert result["n10_cover_output"] == {}  # N10 skipped
        assert mock_llm.call_count == len(mock_llm.responses)
        # Revision notes fed forward to N5 within the attempt
        assert "BetaReader: fix pacing" in result["revise_notes"]
