"""Broken replies, open alerts, and fallbacks must not slip past the review."""
from __future__ import annotations

import json

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.factory.quality_gate import EARLY_REVEAL, review_alerts
from ai_novel.orchestrator.app import evaluate_attempt
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, draft, new_project, run_graph
from tests.test_english_prompt_pipeline import _order, _review, _tasks


# ── a broken reply is not replaced by a piece of itself ───────────────

@pytest.mark.parametrize(
    ("node", "broken"),
    [
        ("N3", '{"veto_power_exercised": true, "vetoed_beats": [{"beat": "Nora says "I did it"", "reason": "r"}], "character_states": {"Nora": {"stress_level": 9}}}'),
        ("N4", '{"selected_path": "the "quiet" one", "path_previews": {"conservative_path": {"summary": "s"}}}'),
        ("N6", '{"note": "a "b"", "scenes": [{"lines": [{"speaker": "Nora", "line": "Hi."}]}]}'),
    ],
)
def test_piece_of_a_broken_reply_counts_as_a_fallback(pg_pool, node, broken):
    replies = {"N4": N4, "N5": N5, "N3": N3, "N6": N6, "N7": "prose", "N8": N8_PASS, "N9": N9_PASS, "N10": N10, node: broken}
    result = run_graph(RecordingLLM(list(replies.values())))
    assert result["fallbacks"] == {node: "unparseable output"}
    assert evaluate_attempt(result)["reviewer"] == "fallback"


def test_broken_record_is_rebuilt_from_the_beats(pg_pool):
    record = '{"summary_200": "Nora says "no"", "world": {"weather": "fog"}}'
    beats = json.dumps({**json.loads(N5), "key_beats": ["Nora leaves the inn."]})
    orch, pid = new_project()
    orch.llm = RecordingLLM([N4, beats, N3, N6, f"prose\n[SUMMARY_JSON]\n{record}", N8_PASS, N9_PASS, N10])
    result = orch.run_chapter_for_project(pid, 1)
    assert result["chapter_summary"] is None
    orch.final_commit(pid, result)
    from ai_novel.memory.l1_buffer import L1Buffer
    [saved] = L1Buffer(pid).get_chapter_summaries()
    assert saved["summary_200"] == "Nora leaves the inn."
    assert ChapterRepository().get(pid, 1) is not None


# ── alerts ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [
    None, "", "None", " none. ", "N/A", "null", False, "no", [], {}, "None detected.", "None found", "No issues.",
    "No violations of established rules", "No out-of-character behavior.", "N/A - all consistent", "Not applicable",
    "nothing", "-", "\u2014", {"alert": False}, {"alert": "none", "detail": None}, ["None."],
])
def test_words_for_no_alert_are_not_alerts(value):
    assert review_alerts({"ooc_alert": value}) == []


@pytest.mark.parametrize("value", [
    "Dale would not beg.", "No one here would confess this early.", "None of the beats explain why Ruth lies.",
    "No motive is given for the betrayal.", "No violations, but Dale knows the code too soon.",
    {"alert": True, "detail": "Dale begs."},
])
def test_real_alerts_are_kept(value):
    [note] = review_alerts({"ooc_alert": value})
    assert note.startswith("Out of character: ") and ("Dale" in note or str(value) in note)


def test_alert_that_never_goes_away_costs_one_round_not_the_book(pg_pool):
    stubborn = json.dumps({**json.loads(N8_PASS), "ooc_alert": "Hm, all fine here."})
    orch, pid = new_project()
    orch.llm = RecordingLLM([N4, *draft("v1"), stubborn, *draft("v2"), stubborn, N9_PASS, N10])
    result = orch.run_chapter_for_project(pid, 1)
    assert evaluate_attempt(result)["passed"] is True and result["n7_prose"] == "v2"


def test_planner_alone_learns_what_came_out_too_early(pg_pool):
    alert = {**json.loads(N8_PASS), "early_reveal_alert": "The letter names the killer."}
    llm = RecordingLLM([N4, *draft("v1"), json.dumps(alert), *draft("v2"), N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert "early_reveal" not in _tasks(llm, "Agent 5")[0]
    assert _tasks(llm, "Agent 5")[1]["early_reveal"] == "The letter names the killer."
    for agent in ("Agent 3", "Agent 6", "Agent 7"):
        assert "names the killer" not in json.dumps(_tasks(llm, agent)[1])


def test_pass_with_an_open_alert_is_revised_with_the_alert_as_its_note(pg_pool):
    alert = {**json.loads(N8_PASS), "early_reveal_alert": "The letter names the killer."}
    llm = RecordingLLM([N4, *draft("v1"), json.dumps(alert), *draft("v2"), N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert result["n7_prose"] == "v2" and _order(llm)[5:10] == ["8", "5", "3", "6", "7"]
    assert _tasks(llm, "Agent 5")[1]["revise_notes"] == [f"BetaReader: {EARLY_REVEAL}"]


def test_alert_reaches_the_writer_even_without_notes(pg_pool):
    review = json.dumps({"verdict": "Revise", "revision_scope": "prose", "ooc_alert": "Dale would not beg.", "revision_notes": ""})
    llm = RecordingLLM([N4, *draft("v1"), review, "v2", N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert _tasks(llm, "Agent 7")[1]["revise_notes"][-1] == "BetaReader: Out of character: Dale would not beg."


# ── where a revision goes ─────────────────────────────────────────────

@pytest.mark.parametrize("broken", ["N5", "N3", "N6"])
def test_text_revision_goes_back_to_the_beats_when_a_node_fell_back(pg_pool, broken):
    first = ["not json" if name == broken else reply for name, reply in (("N5", N5), ("N3", N3), ("N6", N6))]
    llm = RecordingLLM([N4, *first, "v1", _review("verdict", "prose"), *draft("v2"), N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert result["fallbacks"] == {} and result["revise_scope"] == "plan"
    assert evaluate_attempt(result)["passed"] is True


@pytest.mark.parametrize(("scope", "after"), [("prose", "7"), ("plan", "5")])
def test_low_scores_after_a_text_round_follow_the_new_scope(pg_pool, scope, after):
    from ai_novel.factory.chapter_factory import build_chapter_factory
    from ai_novel.memory.l1_buffer import L1Buffer
    from ai_novel.memory.l2_store import L2Store
    from ai_novel.memory.l3_builder import L3Builder
    from ai_novel.models import ChapterState
    from tests._pg_helpers import create_project

    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    doc = l2.read("QA_Thresholds")
    doc.payload = {"logic_consistency_min": 7}
    l2.write(doc)
    low = json.dumps({"verdict": "Pass", "scores": {"logic_consistency": 4}, "revision_scope": scope})
    second = ["v3"] if scope == "prose" else draft("v3")
    llm = RecordingLLM([N4, *draft("v1"), _review("verdict", "prose"), "v2", low, *second, N8_PASS, N9_PASS, N10])
    graph = build_chapter_factory(llm, l2, L1Buffer("p1"), L3Builder("p1"))
    result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config={"configurable": {"thread_id": "t"}})
    assert result["n7_prose"] == "v3" and _order(llm)[8] == after


# ── notes for the next chapter ────────────────────────────────────────

def test_next_chapter_advice_is_not_mixed_into_this_chapters_fixes(pg_pool):
    review = json.dumps({"overall_verdict": "Revise", "revision_scope": "prose", "revision_notes": "Cut the last line.", "theme_re_anchor": "Bring back the sea."})
    llm = RecordingLLM([N4, *draft("v1"), N8_PASS, review, "v2", N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert _tasks(llm, "Agent 7")[1]["revise_notes"] == ["BookCritic: Cut the last line."]


def test_thresholds_hold_only_the_limits_that_apply(pg_pool):
    from ai_novel.memory.l2_store import L2Store
    _, pid = new_project()
    assert all(key.endswith("_min") for key in L2Store(pid).read_payload("QA_Thresholds"))
