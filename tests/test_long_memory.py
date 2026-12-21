"""What each agent may know, and what it still remembers many chapters later."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import get_prompt
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import AGGREGATE_CHARS, MIN_CHAPTER_CHARS, L1Compressor, _shorten
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import ChapterSummary
from tests._pg_helpers import create_project
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, new_project
from tests.test_english_prompt_pipeline import _tasks


def _write(orch, pid: str, seq: int, facts: object = None) -> RecordingLLM:
    beats = json.dumps({**json.loads(N5), "chapter_id": f"CH_{seq:03d}", "exact_facts": facts or []})
    orch.llm = llm = RecordingLLM([N4, beats, N3, N6, "prose", N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    return llm


# ── exact facts ───────────────────────────────────────────────────────

def test_facts_fixed_in_earlier_chapters_reach_the_planner_and_the_reviewer(pg_pool):
    orch, pid = new_project()
    assert "recent_facts" not in _tasks(_write(orch, pid, 1, ["The stamp is green."]), "Agent 5")[0]
    _write(orch, pid, 2)
    llm = _write(orch, pid, 3, ["Nora is 34."])
    known = [{"chapter_id": "CH_001", "exact_facts": ["The stamp is green."]}]
    assert _tasks(llm, "Agent 5")[0]["recent_facts"] == known
    assert _tasks(llm, "Agent 8")[0]["recent_facts"] == known
    for agent in ("plot-architect", "beta-reader"):
        assert "recent_facts" in get_prompt(agent)


# ── the author's direction ────────────────────────────────────────────

@pytest.mark.parametrize(("agent", "sees_it"), [("editor", False), ("plot-architect", True), ("book-critic", True)])
def test_authors_idea_is_kept_from_the_novelist(pg_pool, agent, sees_it):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    doc = l2.read("Genre_Engine")
    doc.payload = {"genre": "cozy mystery", "direction": "the baker did it", "reader_promise": "warmth"}
    l2.write(doc)
    text = assemble_context(agent, l2, L1Buffer("p1"), None, task_input={}, system_instruction="")
    assert ("the baker did it" in text) is sees_it and "warmth" in text


# ── chapters from long ago ────────────────────────────────────────────

def _history(chapters: int, length: int) -> dict:
    create_project("p1")
    buffer = L1Buffer("p1")
    for seq in range(1, chapters + 1):
        text = f"Clue {seq} is found. " + "More happens here. " * (length // 19)
        buffer.append_chapter_summary(ChapterSummary(chapter_id=f"CH_{seq:03d}", summary_200=text.strip()))
    return L1Compressor("p1").get_leveled_history()


@pytest.mark.parametrize(("chapters", "length"), [(30, 60), (40, 1500), (130, 300)], ids=["short", "long", "many"])
def test_every_old_chapter_keeps_a_part_of_its_summary(pg_pool, chapters, length):
    history = _history(chapters, length)
    seen = json.dumps(history)
    assert history["level2_volume_agg"] and bool(history["level3_era_agg"]) == (chapters > 50)
    assert all(f"Clue {seq} is found." in seen for seq in range(1, chapters + 1))
    for level in ("level2_volume_agg", "level3_era_agg"):
        for entry in history[level]:
            limit = max(AGGREGATE_CHARS, MIN_CHAPTER_CHARS * entry["chapter_count"])
            assert len(entry["aggregate_summary"]) <= limit + 2 * entry["chapter_count"]
            assert len(entry["aggregate_summary"]) >= entry["chapter_count"] * MIN_CHAPTER_CHARS // 2


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("Short.", 80, "Short."),
        ("Nora lands. She finds the key, and then", 20, "Nora lands."),
        ("Nora finds the key, then the map", 20, "Nora finds the key…"),
        ("Unbrokenword" * 3, 10, "Unbrokenwo…"),
    ],
)
def test_summaries_are_cut_between_sentences_or_words(text, limit, expected):
    assert _shorten(text, limit) == expected
