"""What each agent may know, and what it still remembers many chapters later."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import get_prompt
from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.earlier_text import MAX_EARLIER_WORDS, format_earlier_chapters
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import AGGREGATE_CHARS, MIN_CHAPTER_CHARS, L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterSummary
from ai_novel.orchestrator.app import _build_initial_manifest
from ai_novel.utils import shorten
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

@pytest.mark.parametrize(("agent", "sees_it"), [("editor", False), ("plot-architect", True), ("book-critic", False)])
def test_authors_idea_is_kept_from_the_novelist_and_the_critic(pg_pool, agent, sees_it):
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
        ("Nora lands late. She asks for Mr. Hale and waits.", 34, "Nora lands late. She asks for Mr…"),
        ("Nora lands at 9 p.m. and calls J. Hale at 9.30 sharp.", 48, "Nora lands at 9 p.m. and calls J. Hale at 9.30…"),
        ("Nora joins the U.S. Navy and sails past Mt. Hood in a storm.", 52, "Nora joins the U.S. Navy and sails past Mt. Hood in…"),
        ('"Is it him?" "No." She shuts the door on Dale.', 20, '"Is it him?" "No."'),
        ("“Go.” She waits for the café to close.", 8, "“Go.”"),
    ],
)
def test_summaries_are_cut_between_sentences_or_words(text, limit, expected):
    assert shorten(text, limit) == expected


def test_summary_from_beats_keeps_every_beat():
    beats = [f"Beat {n}: Nora asks the harbormaster about the ledger that went missing in the storm, and he looks away" for n in range(1, 7)]
    summary = derive_chapter_summary({"key_beats": beats}, None, "CH_001")
    assert all(f"{beat}." in summary.summary_200 for beat in beats)
    assert [event.outcome for event in summary.key_events] == beats[:5]


def test_overlong_beats_are_cut_between_words():
    beat = "Nora walks the whole length of the breakwater " * 40
    summary = derive_chapter_summary({"key_beats": [beat]}, None, "CH_001")
    words = set(beat.split())
    for text, limit in ((summary.summary_200, 1000), (summary.key_events[0].outcome, 300)):
        assert limit * 0.9 < len(text) <= limit + 1 and text.endswith("…")
        assert set(text.rstrip("…").split()) <= words


def test_blurb_keeps_a_two_sentence_logline_whole():
    logline = (
        "When a retired harbor pilot hears the bell of a ship that sank thirty years ago, she has one winter to prove it "
        "never went down. But the only other witness is the man who was paid to forget it, and the town that raised them "
        "both would rather lose its lighthouse than its story."
    )
    assert len(logline) > 200
    assert _build_initial_manifest("p", "d", {"logline": logline}).synopsis == logline
    assert _build_initial_manifest("p", "d", {"logline": f"{logline} " * 5}).synopsis.endswith((".", "…"))
    assert _build_initial_manifest("p", "d", {"logline": None}).synopsis == ""


# ── earlier published chapters ────────────────────────────────────────

def _words(tag: str, count: int) -> str:
    return " ".join([tag, *("word" for _ in range(count - 1))])


def test_format_earlier_chapters_respects_word_limit_and_exact_boundary():
    assert MAX_EARLIER_WORDS == 60_000
    assert format_earlier_chapters([]) == ""

    exact = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 6)]
    rendered = format_earlier_chapters(exact, max_words=100)
    assert "left out" not in rendered
    assert all(f"[Chapter {n}]" in rendered and f"CH{n}TOK" in rendered for n in range(1, 6))

    over = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 9)]
    trimmed = format_earlier_chapters(over, max_words=100)
    for kept in (1, 2, 3, 7, 8):
        assert f"[Chapter {kept}]" in trimmed and f"CH{kept}TOK" in trimmed
    for gone in (4, 5, 6):
        assert f"CH{gone}TOK" not in trimmed
    assert "Chapters 4 to 6 are left out here. The history has their summaries." in trimmed

    single_gap = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 6)]
    one_left_out = format_earlier_chapters(single_gap, max_words=80)
    assert "Chapter 4 is left out here. The history has its summary." in one_left_out
    assert "CH4TOK" not in one_left_out
    assert [f"[Chapter {n}]" in one_left_out for n in (1, 2, 3, 5)] == [True] * 4


def _publish_padded(orch, pid: str, seq: int, middle_token: str) -> RecordingLLM:
    # Keep the middle token far past the 2,500-char closing excerpt used for recent_prose.
    prose = f"Opening {seq}.\n\n{middle_token}\n\n" + ("Middle padding sentence. " * 150) + f"\n\nEnding {seq}."
    orch.llm = llm = RecordingLLM([N4, N5, N3, N6, prose, json.dumps({"edits": []}), N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    return llm


@pytest.mark.self_check
def test_earlier_chapters_reach_only_planners_self_check_and_beta_reader(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)

    ch1 = _publish_padded(orch, pid, 1, "CH1-MIDDLE-FACT")
    assert all("<earlier_chapters>" not in prompt for prompt in ch1.prompts)

    _publish_padded(orch, pid, 2, "CH2-MIDDLE-FACT")
    ch3 = _publish_padded(orch, pid, 3, "CH3-MIDDLE-FACT")

    by_agent: dict[str, str] = {}
    for prompt in ch3.prompts:
        name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1].split(":", 1)[0]
        by_agent[name] = prompt

    assert {"4", "5", "check", "8", "3", "6", "7", "9", "10"} <= by_agent.keys()
    for name in ("4", "5", "check", "8"):
        prompt = by_agent[name]
        assert "<earlier_chapters>" in prompt
        assert prompt.index("CH1-MIDDLE-FACT") < prompt.index("CH2-MIDDLE-FACT")
        marker = "<plan>" if name == "check" else "<active_protocols>"
        assert prompt.index("<earlier_chapters>") < prompt.index(marker)
        if name != "check":
            assert prompt.index("</system_instruction>") < prompt.index("<earlier_chapters>")
    for name in ("3", "6", "7", "9", "10"):
        prompt = by_agent[name]
        assert "<earlier_chapters>" not in prompt
        assert "CH1-MIDDLE-FACT" not in prompt and "CH2-MIDDLE-FACT" not in prompt


@pytest.mark.self_check
def test_rework_keeps_earlier_chapters_prefix_identical(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    _publish_padded(orch, pid, 1, "CH1-MIDDLE-FACT")
    _publish_padded(orch, pid, 2, "CH2-MIDDLE-FACT")

    revise = json.dumps({**json.loads(N8_PASS), "verdict": "Revise", "revision_scope": "plan", "revision_notes": "fix"})
    nothing = json.dumps({"edits": []})
    orch.llm = llm = RecordingLLM([
        N4, N5, N3, N6, "draft1", nothing, revise,
        N5, N3, N6, "draft2", nothing, N8_PASS, N9_PASS, N10,
    ])
    orch.run_chapter_for_project(pid, 3)

    by_agent: dict[str, list[str]] = {"5": [], "check": [], "8": []}
    for prompt in llm.prompts:
        name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1][0]
        if name in by_agent:
            by_agent[name].append(prompt)
    for name, prompts in by_agent.items():
        assert len(prompts) == 2, name
        first, second = prompts
        assert "</earlier_chapters>" in first
        assert first.split("</earlier_chapters>")[0] == second.split("</earlier_chapters>")[0], name


def test_earlier_chapters_are_not_sent_to_l3_search(pg_pool, monkeypatch):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    l1 = L1Buffer("p1")
    l3 = L3Builder("p1")
    queries: list[str] = []
    monkeypatch.setattr(l3, "search", lambda query, top_k=10: queries.append(query) or [])

    ctx = assemble_context(
        "plot-architect",
        l2,
        l1,
        l3,
        task_input={"chapter_seq": 3},
        system_instruction="sys",
        earlier_chapters="UNIQUE-EARLIER-ONLY-TOKEN",
    )
    assert "UNIQUE-EARLIER-ONLY-TOKEN" in ctx
    assert queries and all("UNIQUE-EARLIER-ONLY-TOKEN" not in q for q in queries)


def test_prompts_describe_earlier_chapters_and_voice_check():
    for agent in ("narrative-designer", "plot-architect", "self-check", "beta-reader"):
        assert "`earlier_chapters`" in get_prompt(agent), agent
    assert "last two chapters in `earlier_chapters`" in get_prompt("narrative-designer")
    assert "**Agree with the published text**" in get_prompt("plot-architect")
    assert "**Earlier chapters**" in get_prompt("self-check")
    assert "apart from check 9." in get_prompt("self-check")
    assert "It proves this. It doesn't prove that." in get_prompt("self-check")
    assert "**Voices**" in get_prompt("beta-reader")
    assert "last two in `earlier_chapters`" in get_prompt("beta-reader")
