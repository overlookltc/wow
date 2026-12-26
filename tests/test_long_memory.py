"""What each agent may know, and what it still remembers many chapters later."""
from __future__ import annotations

import ast
import copy
import json

import pytest

from ai_novel.agents.prompts import PROMPTS, get_prompt
from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
from ai_novel.memory.context_assembly import assemble_context, slim_history
from ai_novel.memory.earlier_text import MAX_EARLIER_WORDS, EarlierText, format_earlier_chapters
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


def _publish(orch, pid: str, seq: int, prose: str) -> RecordingLLM:
    orch.llm = llm = RecordingLLM([N4, N5, N3, N6, prose, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    return llm


def _earlier_block(prompt: str) -> str:
    return prompt.split("<earlier_chapters>\n", 1)[1].split("\n  </earlier_chapters>", 1)[0]


def _agent_prompts(llm: RecordingLLM) -> dict[str, str]:
    by_agent: dict[str, str] = {}
    for prompt in llm.prompts:
        name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1].split(":", 1)[0]
        by_agent[name] = prompt
    return by_agent


# ── earlier facts ─────────────────────────────────────────────────────

def test_facts_fixed_in_earlier_chapters_reach_the_planner_and_the_reviewer(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    ch1_prose = "Opening 1.\n\nThe harbor stamp is green.\n\n" + ("Middle padding sentence. " * 150) + "\n\nEnding 1."
    ch1 = _publish(orch, pid, 1, ch1_prose)
    ch2 = _publish(orch, pid, 2, "Opening 2.\n\nNothing about ink.\n\nEnding 2.")
    ch3 = _publish(orch, pid, 3, "Opening 3.\n\nEnding 3.")

    by_agent = _agent_prompts(ch3)
    for name in ("4", "5", "8"):
        assert "The harbor stamp is green." in _earlier_block(by_agent[name])
    for llm in (ch1, ch2, ch3):
        for prompt in llm.prompts:
            assert "recent_facts" not in prompt
    for agent in PROMPTS:
        assert "recent_facts" not in get_prompt(agent), agent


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
    empty = format_earlier_chapters([])
    assert empty == EarlierText("", frozenset()) and not empty
    with pytest.raises(AttributeError):
        empty.text = "changed"  # type: ignore[misc]

    exact = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 6)]
    rendered = format_earlier_chapters(exact, max_words=100)
    assert rendered.chapters == frozenset({1, 2, 3, 4, 5})
    assert "left out" not in rendered.text
    assert all(f"[Chapter {n}]" in rendered.text and f"CH{n}TOK" in rendered.text for n in range(1, 6))

    over = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 9)]
    trimmed = format_earlier_chapters(over, max_words=100)
    assert trimmed.chapters == frozenset({1, 2, 3, 7, 8})
    for kept in (1, 2, 3, 7, 8):
        assert f"[Chapter {kept}]" in trimmed.text and f"CH{kept}TOK" in trimmed.text
    for gone in (4, 5, 6):
        assert f"CH{gone}TOK" not in trimmed.text
    assert "Chapters 4 to 6 are left out here. The history has their summaries." in trimmed.text

    single_gap = [(n, _words(f"CH{n}TOK", 20)) for n in range(1, 6)]
    one_left_out = format_earlier_chapters(single_gap, max_words=80)
    assert one_left_out.chapters == frozenset({1, 2, 3, 5})
    assert "Chapter 4 is left out here. The history has its summary." in one_left_out.text
    assert "CH4TOK" not in one_left_out.text
    assert [f"[Chapter {n}]" in one_left_out.text for n in (1, 2, 3, 5)] == [True] * 4


def test_slim_history_trims_only_included_chapters_without_mutating():
    full_entry = lambda seq: {  # noqa: E731
        "chapter_id": f"CH_{seq:03d}",
        "title": f"Title {seq}",
        "summary_200": f"Summary {seq}.",
        "key_events": [{"outcome": f"event {seq}"}],
        "state_changes": {"character_deltas": [{"id": "PROTAG"}]},
        "unresolved_threads": [f"thread {seq}"],
        "new_elements": [f"element {seq}"],
        "claims": [{"speaker": "Owen", "claim": f"claim {seq}"}],
    }
    history = {
        "level0_full": [full_entry(4), full_entry(5), "stray"],
        "level1_summaries": [
            {"chapter_id": "CH_001", "summary": "s1", "claims": [{"speaker": "Owen", "claim": "c1"}]},
            {"chapter_id": "CH_002", "summary": "s2", "claims": [{"speaker": "Owen", "claim": "c2"}]},
            {"chapter_id": "CH_003", "summary": "s3"},
            None,
        ],
        "level2_volume_agg": [{"chapter_range": "CH_001 - CH_001", "chapter_count": 1, "aggregate_summary": "agg2"}],
        "level3_era_agg": [{"chapter_range": "CH_001 - CH_001", "chapter_count": 1, "aggregate_summary": "agg3"}],
    }
    before = copy.deepcopy(history)

    slimmed = slim_history(history, {1, 3, 5})
    assert history == before

    assert slimmed["level0_full"][0] == full_entry(4)
    assert slimmed["level0_full"][1] == {
        "chapter_id": "CH_005",
        "title": "Title 5",
        "summary_200": "Summary 5.",
        "unresolved_threads": ["thread 5"],
    }
    assert slimmed["level0_full"][2] == "stray"
    assert slimmed["level1_summaries"] == [
        {"chapter_id": "CH_001", "summary": "s1"},
        {"chapter_id": "CH_002", "summary": "s2", "claims": [{"speaker": "Owen", "claim": "c2"}]},
        {"chapter_id": "CH_003", "summary": "s3"},
        None,
    ]
    assert slimmed["level2_volume_agg"] == history["level2_volume_agg"]
    assert slimmed["level3_era_agg"] == history["level3_era_agg"]


def _prose_with_rich_summary(seq: int) -> str:
    record = {
        "chapter_id": f"CH_{seq:03d}",
        "title": f"Harbor {seq}",
        "summary_200": f"Nora checks dock {seq}.",
        "key_events": [{"event_type": "clue", "characters_involved": ["Nora"], "location": "Dock", "outcome": f"found {seq}"}],
        "state_changes": {
            "character_deltas": [{"id": "Nora", "stress_level": "1→2", "location_change": "inn→dock"}],
            "location_deltas": [],
            "seed_deltas": [],
        },
        "unresolved_threads": [f"Who locked gate {seq}?"],
        "new_elements": [f"Brass key {seq} (object): stamped twice."],
        "claims": [{"speaker": "Owen", "claim": f"I left early on day {seq}."}],
    }
    return f"# Chapter {seq}: Harbor {seq}\n\nNora checks dock {seq}.\n\n[SUMMARY_JSON]\n{json.dumps(record)}"


def _level0_from_prompt(prompt: str) -> list[dict]:
    raw = prompt.split("<level0_full>", 1)[1].split("</level0_full>", 1)[0]
    return ast.literal_eval(raw)


def test_chapter_3_slims_history_only_for_agents_with_earlier_text(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    _publish(orch, pid, 1, _prose_with_rich_summary(1))
    _publish(orch, pid, 2, _prose_with_rich_summary(2))

    db_level0 = L1Compressor(pid).get_leveled_history()["level0_full"]
    assert len(db_level0) == 2
    for entry in db_level0:
        assert {"key_events", "state_changes", "new_elements", "claims"} <= entry.keys()

    ch3 = _publish(orch, pid, 3, _prose_with_rich_summary(3))
    by_agent = _agent_prompts(ch3)
    assert {"3", "4", "5", "6", "7", "8", "9", "10"} <= by_agent.keys()
    assert all("recent_facts" not in prompt for prompt in ch3.prompts)

    slim_keys = {"chapter_id", "title", "summary_200", "unresolved_threads"}
    for name in ("4", "5", "8"):
        seen = _level0_from_prompt(by_agent[name])
        assert [entry["chapter_id"] for entry in seen] == ["CH_001", "CH_002"]
        assert seen == [{key: entry[key] for key in slim_keys} for entry in db_level0]

    for name in ("3", "6", "7", "9", "10"):
        assert _level0_from_prompt(by_agent[name]) == db_level0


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
        earlier_chapters=EarlierText("UNIQUE-EARLIER-ONLY-TOKEN", frozenset({1})),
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


def test_exact_facts_prompts_keep_the_list_focused_and_non_mandatory():
    planner = get_prompt("plot-architect")
    assert "no more than 25" in planner
    assert "apart from each `tell`" in planner
    assert "what no scene uses" in planner
    assert "how much the page explains" in planner
    assert "actually brings it up in this chapter" in planner

    editor = get_prompt("editor")
    assert "not a list to recite" in editor
    assert "only when the scene needs it" in editor

    assert "contradicting it is not" in get_prompt("self-check")

    beta = get_prompt("beta-reader")
    assert "does not have to appear" in beta
    assert "only a contradiction" in beta


def test_prompts_require_recalling_earlier_statements_without_leaking():
    planner = get_prompt("plot-architect")
    assert "other than a `clue`" in planner
    assert "who said or wrote it" in planner
    assert "without drawing a hidden truth" in planner
    assert "cannot supply it" in planner

    beta = get_prompt("beta-reader")
    assert "shows that they recall it" in beta
    assert "quote both passages and ask for a `prose` revision" in beta
    assert "does not apply to a `clue`" in beta


def test_prompts_trace_objects_numbers_and_acquaintances():
    n4_init = get_prompt("narrative-designer-init")
    assert "that object is one readers have already seen" in n4_init

    n5 = get_prompt("plot-architect")
    assert "**No unearned tools**" not in n5
    assert "object a `setup` or `clue` sits on" in n5
    assert "from the fifth to the ninth is four days" in n5
    assert "character_assets_used" in n5
    assert "The first time the main character meets someone" in n5

    n6 = get_prompt("dialog-specialist")
    assert "Do not make up a number" in n6
    assert "World_Codex" not in n6

    n7 = get_prompt("editor")
    assert "Do not make up a number" in n7
    assert "`World_Codex`" in n7

    n8 = get_prompt("beta-reader")
    assert '"continuity_checks":' in n8
    assert "In chapter 1 (when there is no `earlier_chapters`)" in n8
    assert "do not penalize items for being \"not shown\"" in n8


def test_prompts_check_how_the_world_works():
    n5 = get_prompt("plot-architect")
    assert "world's core mechanism" in n5 and "keeping the same terms" in n5
    assert "if that sentence was a `tell` or `standing` lie" in n5 and "reported speech" in n5

    check = get_prompt("self-check")
    assert "up to six items" in check
    assert "in chapter 1, when there is no `earlier_chapters`" in check
    assert check.index('"workings":') < check.index('"problems":')

    n8 = get_prompt("beta-reader")
    assert "up to fifteen items" in n8
    assert "how things work" in n8
    assert "Skip false statements in `lies`" in n8
    assert "<rule, object, number, or person>" in n8


@pytest.mark.self_check
def test_beta_continuity_checks_do_not_leak_or_break_commit(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    checks = [{"item": "brass key", "here": "she used it", "earlier": "CONTINUITY-CHECK-ONLY-TOKEN"}]
    revise = json.dumps({
        **json.loads(N8_PASS),
        "verdict": "Revise",
        "revision_scope": "plan",
        "revision_notes": "Explain where the key came from.",
        "continuity_checks": checks,
    })
    passed = json.dumps({**json.loads(N8_PASS), "continuity_checks": checks})
    nothing = json.dumps({"problems": [], "edits": []})
    orch.llm = llm = RecordingLLM([
        N4, N5, N3, N6, "draft1", nothing, revise,
        N5, N3, N6, "draft2", nothing, passed, N9_PASS, N10,
    ])
    result = orch.run_chapter_for_project(pid, 1)
    assert result["n8_beta_report"]["continuity_checks"] == checks
    assert "CONTINUITY-CHECK-ONLY-TOKEN" not in json.dumps(result["revise_notes"])
    assert any("Explain where the key came from." in note for note in result["revise_notes"])
    for prompt in llm.prompts:
        assert "CONTINUITY-CHECK-ONLY-TOKEN" not in prompt
    orch.final_commit(pid, result)
