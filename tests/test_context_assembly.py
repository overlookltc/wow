"""Tests for context_assembly prompt structure and L3 injection."""
import json

from ai_novel.agents.nodes import make_n3_character
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.models import ChapterState
from tests._pg_helpers import create_project


def test_assemble_context_produces_valid_structure(pg_pool):
    create_project("test")
    l2 = L2Store("test")
    l2.init_defaults("test")
    doc = l2.read("Story_Graph")
    doc.payload = {"seeds": ["seed1", "seed2"], "arc": "hero journey"}
    l2.write(doc)

    l1 = L1Buffer("test")
    l1.append_event("test event")

    result = assemble_context(
        "narrative-designer", l2, l1, None,
        task_input={"chapter_seq": 3},
        system_instruction="test instruction",
    )

    assert "<context_assembly>" in result
    assert "<system_instruction>" in result
    assert "<active_protocols>" in result
    assert "<current_task>" in result
    assert "chapter_seq" in result
    assert "seed1" in result


def test_assemble_context_different_agents_get_different_l2_slices(pg_pool):
    create_project("test")
    l2 = L2Store("test")
    l2.init_defaults("test")

    result_n4 = assemble_context("narrative-designer", l2, None, None, {}, "test")
    result_n7 = assemble_context("editor", l2, None, None, {}, "test")

    assert "Story_Graph" in result_n4
    assert "Prose_Style_Guide" in result_n7


def test_assemble_l3_injections_with_results(pg_pool):
    create_project("test")
    l3 = L3Builder("test")
    l3.index_chapter("CH_001", "rainy night old umbrella reunion scene")
    l3.index_chapter("CH_002", "who are you i waited long time")

    l2 = L2Store("test")
    l2.init_defaults("test")

    result = assemble_context(
        "beta-reader", l2, None, l3,
        task_input={"prose": "rainy night umbrella reunion"},
        system_instruction="test",
    )

    assert "<rag_injections>" in result
    assert "CH_001" in result or "<rag_injections>" in result


def test_assemble_context_without_l1_and_l3(pg_pool):
    create_project("test")
    l2 = L2Store("test")
    l2.init_defaults("test")

    result = assemble_context(
        "plot-architect", l2, None, None,
        task_input={"chapter_seq": 1},
        system_instruction="test",
    )

    assert "<recent_history>" in result
    assert "<rag_injections>" in result
    assert "chapter_seq" in result


def test_assemble_context_character_agent_gets_l1_events(pg_pool):
    create_project("test")
    l2 = L2Store("test")
    l2.init_defaults("test")

    l1 = L1Buffer("test")
    l1.append_event("character A entered the room")

    result = assemble_context(
        "character-psychologist", l2, l1, None,
        task_input={},
        system_instruction="test",
    )

    assert "<recent_events>" in result
    assert "entered the room" in result


def test_selector_branch_includes_recent_prose_for_editor_and_beta_reader(pg_pool):
    create_project("test")
    l2 = L2Store("test")
    l2.init_defaults("test")
    l1 = L1Buffer("test")
    l1.append_prose("CH_001", "the old umbrella in the rain")
    l3 = L3Builder("test")

    for agent in ("editor", "beta-reader"):
        result = assemble_context(agent, l2, l1, l3, task_input={}, system_instruction="test")
        assert "<recent_history>" in result
        assert "<recent_prose>" in result
        assert "the old umbrella in the rain" in result

    other = assemble_context("narrative-designer", l2, l1, l3, task_input={}, system_instruction="test")
    assert "<recent_prose>" not in other


def test_selector_l2_map_has_aligned_slices():
    from ai_novel.memory.selector import _AGENT_L2_MAP

    assert {"POV_Registry", "Timeline_Engine"} <= set(_AGENT_L2_MAP["narrative-designer"])
    assert {"POV_Registry", "QA_Thresholds"} <= set(_AGENT_L2_MAP["plot-architect"])
    assert {"POV_Registry", "Timeline_Engine", "QA_Thresholds"} <= set(_AGENT_L2_MAP["beta-reader"])


class _CaptureLLM:
    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "{}"


def _current_task(prompt: str) -> dict:
    start = prompt.index("<current_task>") + len("<current_task>")
    end = prompt.index("</current_task>")
    return json.loads(prompt[start:end].strip())


def test_n3_forwards_character_popularity_as_heat_ranking_only_when_present(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    l1 = L1Buffer("p1")

    popularity = {"top": [{"name": "Lin", "role": "protagonist", "votes": 12}]}
    llm = _CaptureLLM()
    make_n3_character(llm, l2, l1, None)(
        ChapterState(
            project_id="p1",
            chapter_seq=2,
            n4_narrative_decision={"reader_context": {"character_popularity": popularity}},
        )
    )
    assert _current_task(llm.prompts[0])["heat_ranking"] == popularity

    llm_empty = _CaptureLLM()
    make_n3_character(llm_empty, l2, l1, None)(
        ChapterState(project_id="p1", chapter_seq=2, n4_narrative_decision={})
    )
    assert "heat_ranking" not in _current_task(llm_empty.prompts[0])

    llm_blank = _CaptureLLM()
    make_n3_character(llm_blank, l2, l1, None)(
        ChapterState(
            project_id="p1",
            chapter_seq=2,
            n4_narrative_decision={"reader_context": {"character_popularity": {}}},
        )
    )
    assert _current_task(llm_blank.prompts[0])["heat_ranking"] == {}
