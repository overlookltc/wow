"""The writer corrects slips in a new draft before the review, and nothing larger."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import get_prompt
from ai_novel.agents.self_check import MAX_EDIT_WORDS, MAX_HABIT_EDITS, apply_edits, correct_chapter
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, draft, new_project, run_graph

DRAFT = "\n\n".join([
    "# Chapter 1: Fog",
    "I took the register out of the desk drawer.",
    "Mavis read it twice. Mavis read it twice.",
    "I closed the register and locked the office.",
    "The porch was cold.",
    "The register lay open in the dark.",
])


def _edit(find: object, replace: object) -> dict:
    return {"find": find, "replace": replace}


def _check(*edits: dict) -> str:
    return json.dumps({"problems": ["p"], "edits": list(edits)})


# ── which edits are applied ───────────────────────────────────────────

def test_corrections_change_only_the_quoted_text():
    prose, refused = apply_edits(DRAFT, [_edit("the desk drawer", "the counter shelf"), _edit("lay open", "lay closed")])
    assert refused == []
    assert prose == DRAFT.replace("the desk drawer", "the counter shelf").replace("lay open", "lay closed")


def test_later_edits_see_earlier_ones():
    prose, refused = apply_edits(DRAFT, [_edit("desk drawer", "counter shelf"), _edit("counter shelf", "window shelf")])
    assert "window shelf" in prose and refused == []


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (_edit("not in the draft", "x"), "missing or not unique"),
        (_edit("Mavis read it twice.", "Mavis read it once."), "missing or not unique"),
        (_edit("# Chapter 1: Fog", "# Chapter 1: Mist"), "title"),
        (_edit("The porch was cold.", "The porch was cold, and I knew then what it meant to be alone."), "lengthens the ending"),
        (_edit("the desk drawer", "word " * (MAX_EDIT_WORDS + 1)), "too large"),
        (_edit("  ", "x"), "malformed"),
        (_edit("the desk drawer", None), "malformed"),
        (_edit(["the desk drawer"], "x"), "malformed"),
        ("the desk drawer", "malformed"),
        (None, "malformed"),
    ],
    ids=["absent", "ambiguous", "title", "padded_ending", "too_large", "blank", "no_replacement", "list", "string", "null"],
)
def test_unsafe_edits_are_refused_and_the_rest_still_apply(edit, reason):
    prose, refused = apply_edits(DRAFT, [edit, _edit("locked the office", "locked the door")])
    assert prose == DRAFT.replace("locked the office", "locked the door")
    assert len(refused) == 1 and reason in refused[0]


def test_an_edit_that_runs_into_the_ending_counts_as_the_ending():
    find = "Mavis read it twice.\n\nI closed the register"
    prose, refused = apply_edits(DRAFT, [_edit(find, find + " slowly and with great care")])
    assert prose == DRAFT and "ending" in refused[0]


def test_passages_before_the_ending_may_grow():
    longer = "the counter shelf, where I had left it that morning"
    assert longer in apply_edits(DRAFT, [_edit("the desk drawer", longer)])[0]


@pytest.mark.parametrize("edits", [None, {}, "none", 3, []])
def test_no_usable_edits_leaves_the_draft_alone(edits):
    assert apply_edits(DRAFT, edits) == (DRAFT, [])


# ── the step in the chapter graph ─────────────────────────────────────

@pytest.mark.self_check
def test_review_and_result_use_the_corrected_draft(pg_pool):
    beats = json.dumps({**json.loads(N5), "exact_facts": ["The desk is stuck shut."]})
    llm = RecordingLLM([N4, beats, N3, N6, DRAFT, _check(_edit("the desk drawer", "the counter shelf")), N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert "the counter shelf" in result["n7_prose"] and "desk drawer" not in result["n7_prose"]
    check, review = llm.prompts[5], llm.prompts[6]
    assert check.startswith(get_prompt("self-check")) and DRAFT in check and "The desk is stuck shut." in check
    assert "the counter shelf" in review


@pytest.mark.self_check
def test_only_new_drafts_are_checked(pg_pool):
    def revise(scope: str) -> str:
        return json.dumps({"verdict": "Revise", "scores": {}, "revision_notes": "n", "revision_scope": scope})

    llm = RecordingLLM([
        N4, *draft("v1"), _check(), revise("prose"),
        "v2", revise("plan"),
        *draft("v3"), _check(), N8_PASS, N9_PASS, N10,
    ])
    assert run_graph(llm)["n7_prose"] == "v3"
    checks = [n for n, prompt in enumerate(llm.prompts) if prompt.startswith(get_prompt("self-check"))]
    assert checks == [5, 13] and len(llm.prompts) == 17


@pytest.mark.self_check
@pytest.mark.parametrize("reply", ["", "not json", "[]", '{"edits": "none"}', '{"edits": [NaN]}'])
def test_unusable_reply_keeps_the_draft(pg_pool, reply):
    llm = RecordingLLM([N4, *draft(DRAFT), reply, N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert result["n7_prose"] == DRAFT and result["n9_critic_report"]["overall_verdict"] == "Pass"


@pytest.mark.self_check
def test_failed_check_does_not_lose_the_chapter(pg_pool):
    class Flaky(RecordingLLM):
        def __call__(self, prompt: str) -> str:
            if prompt.startswith(get_prompt("self-check")):
                raise RuntimeError("cut off")
            return super().__call__(prompt)

        invoke = __call__

    assert run_graph(Flaky([N4, *draft(DRAFT), N8_PASS, N9_PASS, N10]))["n7_prose"] == DRAFT


@pytest.mark.self_check
def test_empty_draft_is_not_checked(pg_pool):
    llm = RecordingLLM([N4, *draft(""), N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert not any(prompt.startswith(get_prompt("self-check")) for prompt in llm.prompts)


@pytest.mark.self_check
def test_published_chapter_is_the_corrected_one(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=3)
    orch.llm = RecordingLLM([N4, *draft(DRAFT), _check(_edit("the desk drawer", "the counter\u0000 shelf")), N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    with pg_pool.connection() as conn:
        content = conn.execute("SELECT content FROM chapters WHERE project_id = %s", (pid,)).fetchone()["content"]
    assert "the counter shelf" in content and "\u0000" not in content


# ── worn gestures ─────────────────────────────────────────────────────

GESTURES = "Nora touched the key in her pocket. It rained. Nora touched the key in her pocket.\n\nThe bell rang.\n\nA\n\nB\n\nC"


def test_refused_change_of_gesture_does_not_hold_back_the_record():
    record = {"summary_200": "The spare key is in Nora's pocket."}
    fix = _edit("in Nora's pocket", "in the drawer")
    gesture = _edit("Nora touched the key in her pocket.", "Nora looked up.")
    prose, fixed, refused = correct_chapter(GESTURES, record, {"habit_edits": [gesture], "record_edits": [fix]})
    assert prose == GESTURES and fixed["summary_200"] == "The spare key is in the drawer." and len(refused) == 1
    # The same edit offered as a correction of fact does hold it back.
    assert correct_chapter(GESTURES, record, {"edits": [gesture], "record_edits": [fix]})[1]["summary_200"] == record["summary_200"]


def test_gestures_change_after_the_facts_and_only_a_few_of_them():
    assert MAX_HABIT_EDITS == 10
    report = {"edits": [_edit("The bell rang.", "The clock struck.")], "habit_edits": [_edit("The clock struck.", "A clock struck.")]}
    assert "A clock struck." in correct_chapter(GESTURES, None, report)[0]
    text = " ".join(f"Gesture number{n} here." for n in range(MAX_HABIT_EDITS + 2)) + "\n\nA\n\nB\n\nC"
    prose, _, _ = correct_chapter(text, None, {"habit_edits": [_edit(f"number{n} ", f"changed{n} ") for n in range(MAX_HABIT_EDITS + 2)]})
    assert prose.count("changed") == MAX_HABIT_EDITS


@pytest.mark.parametrize("habits", [None, "x", {}, 3, [None, "x", {"find": 1}]])
def test_unusable_gesture_edits_leave_the_draft_alone(habits):
    assert correct_chapter(GESTURES, None, {"habit_edits": habits})[0] == GESTURES


def test_workings_field_does_not_affect_corrections_or_record():
    record = {"summary_200": "The gate opens at dusk."}
    report = {
        "workings": [{"here": "only at night", "earlier": "Chapter 1: opens at dusk"}],
        "edits": [_edit("the desk drawer", "the counter shelf")],
        "record_edits": [_edit("at dusk", "at night")],
    }
    prose, fixed, refused = correct_chapter(DRAFT, record, report)
    assert refused == []
    assert "the counter shelf" in prose
    assert "workings" not in prose
    assert fixed == {"summary_200": "The gate opens at night.", "claims": []}
    assert "workings" not in fixed


@pytest.mark.self_check
def test_workings_field_is_not_stored_or_forwarded(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=3)
    reply = json.dumps({
        "workings": [{"here": "only at night", "earlier": "WORKINGS-ONLY-TOKEN"}],
        "edits": [_edit("the desk drawer", "the counter shelf")],
    })
    orch.llm = llm = RecordingLLM([N4, *draft(DRAFT), reply, N8_PASS, N9_PASS, N10])
    result = orch.run_chapter_for_project(pid, 1)
    assert "WORKINGS-ONLY-TOKEN" not in json.dumps(result.get("revise_notes", []))
    orch.final_commit(pid, result)

    for prompt in llm.prompts:
        assert "WORKINGS-ONLY-TOKEN" not in prompt
    with pg_pool.connection() as conn:
        content = conn.execute("SELECT content FROM chapters WHERE project_id = %s", (pid,)).fetchone()["content"]
        summaries = conn.execute("SELECT * FROM chapter_summaries WHERE project_id = %s", (pid,)).fetchall()
    assert "the counter shelf" in content
    assert "WORKINGS-ONLY-TOKEN" not in content
    assert "WORKINGS-ONLY-TOKEN" not in json.dumps(summaries, default=str)
