"""Routes by which a hidden truth could reach the novelist, and records that must match the text."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import get_prompt
from ai_novel.agents.self_check import correct_chapter
from ai_novel.factory.quality_gate import EARLY_REVEAL
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.lie_ledger import lies_for_planners, lies_for_writers, plan_lies, record_chapter
from ai_novel.models import EnhancedDirection
from ai_novel.orchestrator.app import NovelOrchestrator
from tests.test_chapter_retry import INIT, N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, draft
from tests.test_english_prompt_pipeline import _task, _tasks
from tests.test_lie_ledger import VOLUMES, lie
from tests.test_lies_in_chapters import TRUTH, _book, _ledger, _write


# ── who learns the truth ──────────────────────────────────────────────

def _found(notes: object, direction: str | EnhancedDirection = "lie novel") -> tuple[RecordingLLM, str]:
    """Found a book whose whole plan names the truth, with the planner's ``notes`` on the cast."""
    story = {
        "arc": f"In the end: {TRUTH}", "themes": ["Who may read the record?"], "convergence_protocol": TRUTH,
        "volume_structure": [{"volume": 1, "chapters": 10, "summary": f"Chapter 3 shows that {TRUTH}"}],
        "seeds": [f"A stub. Payoff: {TRUTH}"], "lies": [lie()], "cast_notes": notes,
    }
    llm = RecordingLLM([INIT[0], INIT[1], json.dumps(story), INIT[3]])
    return llm, NovelOrchestrator(llm).init_project(direction)


def test_cast_is_created_from_what_everyone_knows(pg_pool):
    willa = {"name": "Willa", "age": 34, "public_role": "Keeps the harbor log.", "ties": "Buys bread from Owen."}
    llm, pid = _found([{**willa, "secret": TRUTH}, "junk"], f"A ferry mystery. The twist: {TRUTH}")
    planner, cast = llm.prompts[2:4]
    assert TRUTH in planner
    assert not any(hidden in cast for hidden in (TRUTH, lie()["claim"], lie()["motive"], lie()["clues"][0]["detail"]))
    assert _task(cast) == {
        "cast_notes": [willa, {"name": lie()["speaker"]}], "themes": ["Who may read the record?"],
        "world_codex": _task(cast)["world_codex"], "genre_engine": {**json.loads(INIT[0])},
    }
    assert _task(cast)["world_codex"]["setting"] == "S"
    store = L2Store(pid)
    assert TRUTH in store.read_payload("Genre_Engine")["direction"]
    assert store.read_payload("Story_Graph")["cast_notes"] == _task(cast)["cast_notes"]


@pytest.mark.parametrize("notes", [None, "x", {}, [], [3], [{"name": "<name>"}], [{"ties": "t"}], [{"name": ["Owen"]}]])
def test_unusable_cast_notes_still_name_every_liar(pg_pool, caplog, notes):
    llm, _ = _found(notes)
    assert _task(llm.prompts[3])["cast_notes"] == [{"name": lie()["speaker"]}]
    assert TRUTH not in llm.prompts[3] and "no usable cast notes" in caplog.text


def test_liar_in_the_notes_is_not_listed_twice(pg_pool):
    llm, _ = _found([{"name": f" {lie()['speaker'].upper()} ", "ties": "t"}])
    assert len(_task(llm.prompts[3])["cast_notes"]) == 1


def test_authors_choices_for_the_cast_reach_the_planner_who_keeps_the_secrets(pg_pool):
    hints = {"antagonist_hint": "the priest did it", "core_relationship": "secretly siblings", "supporting_count": "4"}
    direction = EnhancedDirection(
        story_seed="lie novel", protagonist_concept="a harbor clerk", protagonist_flaw="proud", antagonist_concept=hints["antagonist_hint"],
        core_relationship=hints["core_relationship"], supporting_count=4, character_suggestions=[{"type": "mentor"}],
    )
    llm, _ = _found([], direction)
    planner, cast = map(_task, llm.prompts[2:4])
    shared = {"protagonist_hint": "a harbor clerk", "protagonist_flaw": "proud"}
    assert {**hints, **shared, "character_roles": '[{"type": "mentor"}]'}.items() <= planner.items()
    assert shared.items() <= cast.items() and not {*hints, "character_roles", "direction"} & cast.keys()
    assert "the priest did it" not in llm.prompts[3]


def test_planner_is_told_that_cast_notes_are_public():
    assert "Never write or hint at a secret" in get_prompt("narrative-designer-init")
    cast = get_prompt("character-psychologist-init")
    assert "Make nobody look guilty, and clear nobody." in cast and "Do not invent a secret, a lie, an alibi" in cast
    assert "Set every memory away from that event" in cast


def test_critic_and_character_audit_do_not_read_the_story_plan(pg_pool):
    orch, pid = _book([lie()])
    store = L2Store(pid)
    plan, anchor, genre = (store.read(name) for name in ("Story_Graph", "Thematic_Anchor", "Genre_Engine"))
    # The ledger is not the only part of the plan that names the truth.
    plan.payload.update({
        "arc": f"In the end: {TRUTH}",
        "seeds": [f"Chapter 1: a stub. Payoff: {TRUTH}"],
        "convergence_protocol": f"The trails meet: {TRUTH}",
    })
    plan.payload["volume_structure"][0]["summary"] = f"Chapter 3 shows that {TRUTH}"
    anchor.payload["themes"] = ["Who may read the record?"]
    genre.payload["direction"] = f"A ferry mystery. The twist: {TRUTH}"
    for doc in (plan, anchor, genre):
        store.write(doc)
    llm = _write(orch, pid, 1)
    motive = lie()["motive"]
    for marker, agent_id in (("You are Agent 9", "book-critic"), ("You are Agent 3", "character-psychologist")):
        written = next(p for p in llm.prompts if marker in p)
        without_index = assemble_context(agent_id, store, L1Buffer(pid), None, task_input={}, system_instruction="")
        for prompt in (written, without_index):
            assert TRUTH not in prompt and motive not in prompt
            assert "lie_ledger" not in prompt and "<Story_Graph>" not in prompt
            if agent_id == "book-critic":
                assert "Who may read the record?" in prompt
    for cover in (
        next(p for p in llm.prompts if "You are Agent 10" in p),
        assemble_context("cover-designer", store, L1Buffer(pid), None, task_input={}, system_instruction=""),
    ):
        assert TRUTH not in cover
    assert f"Payoff: {TRUTH}" in llm.prompts[0]


WORLD_SECRET = "The harbor master sank the ferry."


@pytest.mark.self_check
def test_world_hidden_truths_stop_at_the_planner(pg_pool):
    world = {**json.loads(INIT[1]), "hidden_truths": [WORLD_SECRET]}
    story = {**json.loads(INIT[2]), "lies": [lie()]}
    init_llm = RecordingLLM([INIT[0], json.dumps(world), json.dumps(story), INIT[3]])
    orch = NovelOrchestrator(init_llm)
    pid, proposal = orch.init_project_with_proposal("A harbor mystery.")

    assert _task(init_llm.prompts[2])["hidden_truths"] == [WORLD_SECRET]
    assert WORLD_SECRET not in init_llm.prompts[3]
    assert "hidden_truths" not in _task(init_llm.prompts[3])
    assert "hidden_truths" not in _task(init_llm.prompts[3])["world_codex"]

    store = L2Store(pid)
    assert "hidden_truths" not in store.read_payload("World_Codex")
    assert WORLD_SECRET not in json.dumps(store.read_payload("World_Codex"))
    assert "hidden_truths" not in store.read_payload("Story_Graph")

    world_section = proposal.split("## World\n", 1)[1].split("\n## Protagonist", 1)[0]
    assert WORLD_SECRET not in world_section and "hidden_truths" not in world_section

    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    ch1_llm = _write(orch, pid, 1, check=json.dumps({"problems": [], "edits": []}))
    by_agent = {}
    for prompt in ch1_llm.prompts:
        name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1][0]
        by_agent[name] = prompt
    assert {"3", "6", "7", "check", "9"} <= by_agent.keys()
    for name in ("3", "6", "7", "check", "9"):
        assert WORLD_SECRET not in by_agent[name] and "hidden_truths" not in by_agent[name]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"hidden_truths": None}, None),
        ({"hidden_truths": "The ferry log was altered."}, ["The ferry log was altered."]),
        ({"hidden_truths": [3, "", "<what really happened>"]}, None),
        ({}, None),
        ({"hidden_truths": [3, "", "<what really happened>", "The bell was muted."]}, ["The bell was muted."]),
    ],
)
def test_malformed_world_hidden_truths_are_filtered(pg_pool, extra, expected):
    world = {**json.loads(INIT[1]), **extra}
    llm = RecordingLLM([INIT[0], json.dumps(world), INIT[2], INIT[3]])
    pid = NovelOrchestrator(llm).init_project("lie novel")

    assert _task(llm.prompts[2]).get("hidden_truths") == expected
    assert "hidden_truths" not in _task(llm.prompts[3])
    assert "hidden_truths" not in _task(llm.prompts[3])["world_codex"]
    assert "hidden_truths" not in L2Store(pid).read_payload("World_Codex")
    assert all(secret not in llm.prompts[3] for secret in (expected or ()))
    assert "<what really happened>" not in llm.prompts[3]


def test_prompts_isolate_secrets_during_init_and_character_audit():
    world_builder = get_prompt("world-builder")
    assert "hidden_truths" in world_builder
    assert "well-informed local" in world_builder
    assert "never make anyone look suspicious" in world_builder

    genre_specialist = get_prompt("genre-specialist")
    assert "back-cover copy" in genre_specialist
    assert "the planner reads `direction` directly" in genre_specialist

    planner_init = get_prompt("narrative-designer-init")
    assert "`hidden_truths` (if any)" in planner_init
    assert "never put plot secrets in them" in planner_init

    psychologist = get_prompt("character-psychologist")
    assert "You are not told the truth" in psychologist
    assert "do not guess why they lie" in psychologist


def test_critic_does_not_read_what_the_beta_reader_knows(pg_pool):
    """An alert that stands after a revision goes with a Pass, so the critic comes next."""
    knows = {**json.loads(N8_PASS), "evidence": {"plot": f"Nobody can tell yet that {TRUTH}"},
             "persona_reviews": {"skimmer": TRUTH}, "early_reveal_alert": f"The narration says that {TRUTH}"}
    orch, pid = _book([lie()])
    orch.llm = llm = RecordingLLM([N4, *draft("v1"), json.dumps(knows), *draft("v2"), json.dumps(knows), N9_PASS, N10])
    orch.run_chapter_for_project(pid, 1)
    [critic] = [p for p in llm.prompts if "You are Agent 9" in p]
    assert TRUTH not in critic


@pytest.mark.parametrize("verdict", ["Revise", "Reject"])
def test_alert_does_not_carry_the_truth_to_the_writers(pg_pool, verdict):
    review = {**json.loads(N8_PASS), "verdict": verdict, "revision_scope": "plan", "early_reveal_alert": f"The narration says that {TRUTH}", "revision_notes": "Cut the line about the harbor."}
    orch, pid = _book([lie()])
    if verdict == "Revise":
        replies = [N4, *draft("v1"), json.dumps(review), *draft("v2"), N8_PASS, N9_PASS, N10]
    else:
        replies = [N4, *draft("v1"), json.dumps(review), N4, *draft("v2"), N8_PASS, N9_PASS, N10]
    orch.llm = llm = RecordingLLM(replies)
    orch.run_chapter_for_project(pid, 1)
    for agent in ("Agent 6", "Agent 7"):
        last = _tasks(llm, agent)[-1]
        assert TRUTH not in json.dumps(last)
        assert any(EARLY_REVEAL in note for note in last["revise_notes"])
        assert any("Cut the line about the harbor." in note for note in last["revise_notes"])


def test_critic_who_is_not_told_the_plan_leaves_lies_and_clues_alone():
    prompt = get_prompt("book-critic")
    assert "Characters may lie, so a contradiction may be deliberate" in prompt
    assert not any(reason in prompt for reason in ("unclear clue", "wrong name or date", "missing cause or motive"))


def test_agents_whose_words_reach_the_novelist_are_told_so():
    for agent in ("character-psychologist-init", "narrative-designer", "character-psychologist", "plot-architect", "beta-reader", "book-critic"):
        assert "the novelist" in get_prompt(agent).lower()
    assert "Your notes and alerts reach the novelist" in get_prompt("beta-reader")


def test_sensible_excuse_for_a_clue_reaches_planners_and_writers():
    excuse = "Tides run late in fog."
    ledger = plan_lies([lie(reader_first=True, misreading=excuse), lie(), lie(tell_chapter=2, clues=[{"chapter": 3, "detail": "d"}], expose_chapter=4), lie(tell_chapter=2, clues=[{"chapter": 3, "detail": "e"}], expose_chapter=4)], VOLUMES)
    planned = lies_for_planners(record_chapter(ledger, 1), 2)
    assert [item.get("misreading") for item in planned["clue"]] == [excuse, None]
    assert [item.get("misreading") for item in lies_for_writers(planned)["clue"]] == [excuse, None]


# ── what the reviewer reports ─────────────────────────────────────────

@pytest.mark.parametrize(
    "checks",
    [
        {"LIE_001:tell": "missing (he never says it)"}, {"LIE_001:tell": "not_on_page"}, {"LIE_001:tell": "absent"},
        {"LIE_001:tell": None}, {"LIE_001:tell": {"status": "missing"}}, {" lie_001:tell ": "missing"},
        [{"item_id": "LIE_001:tell", "status": "missing"}], {"LIE_001:tell": False}, {"LIE_001:tell": "No"},
    ],
)
def test_anything_but_on_the_page_stays_due(checks, caplog):
    assert record_chapter(plan_lies([lie()], VOLUMES), 1, checks)[0]["told_in"] is None
    assert "stays due" in caplog.text


@pytest.mark.parametrize(
    "checks",
    [
        {"LIE_001:tell": "on_page"}, {"LIE_001:tell": "On page."}, {"LIE_001:tell": "on the page"}, {"LIE_001:tell": True},
        {"LIE_001:tell": {"on_page": True}}, {"LIE_001:tell": "found"}, [{"item_id": ["LIE_001:tell"], "status": "missing"}],
        {"lie_001:TELL": {"status": "on_page"}}, [{"item_id": "LIE_001:tell", "status": "on_page"}, "junk"],
    ],
)
def test_items_on_the_page_are_recorded(checks):
    assert record_chapter(plan_lies([lie()], VOLUMES), 1, checks)[0]["told_in"] == 1


# ── the record follows the text ───────────────────────────────────────

def _edit(find: str, replace: str) -> dict[str, str]:
    return {"find": find, "replace": replace}


TEXT = "The clock said 6:50.\n\nDale took the blue cup.\n\nRain fell.\n\nThe clock said 6:50."


def _record(**changes) -> dict:
    return {"summary_200": "At 6:50 Dale takes the blue cup. Ruth is innocent.", "claims": [], **changes}


def test_record_keeps_the_old_wording_when_the_text_does():
    report = {
        "edits": [_edit("The clock said 6:50.", "The clock said 6:30."), _edit("blue cup", "green cup")],
        "record_edits": [_edit("At 6:50", "At 6:30"), _edit("blue cup", "green cup"), _edit("Ruth is innocent", "Ruth says she is innocent")],
    }
    prose, record, refused = correct_chapter(TEXT, _record(), report)
    assert "6:30" not in prose and "green cup" in prose
    assert record["summary_200"] == "At 6:50 Dale takes the green cup. Ruth says she is innocent."
    assert len(refused) == 2


def test_record_follows_a_correction_the_text_took():
    report = {"edits": [_edit("Dale took the blue cup", "Dale took the red cup")], "record_edits": [_edit("the blue cup", "the red cup")]}
    prose, record, refused = correct_chapter(TEXT, _record(), report)
    assert "red cup" in prose and "red cup" in record["summary_200"] and refused == []


def test_record_may_repeat_a_change_the_text_took_in_another_place():
    report = {
        "edits": [_edit("The clock said 6:50.", "Dale said the clock was slow."), _edit("Rain fell.", "Rain fell on Dale.")],
        "record_edits": [_edit("Ruth is innocent", "Dale is innocent")],
    }
    prose, record, _ = correct_chapter(TEXT, _record(summary_200="Ruth is innocent."), {**report, "edits": report["edits"] + [_edit("the blue cup", "Ruth's blue cup")]})
    assert "Rain fell on Dale." in prose and record["summary_200"] == "Dale is innocent."


@pytest.mark.parametrize("edits", [None, "x", ["junk", {"find": 3}], [_edit("", "")]])
def test_malformed_corrections_change_nothing(edits):
    assert correct_chapter(TEXT, _record(), {"edits": edits, "record_edits": edits})[:2] == (TEXT, _record())


def test_claim_that_was_emptied_is_dropped():
    rumor = {"speaker": "", "claim": "The inn is haunted."}
    record = _record(claims=[{"speaker": "Owen", "claim": "I was home."}, rumor])
    fixed = correct_chapter(TEXT, record, {"record_edits": [_edit("I was home.", "")]})[1]
    assert fixed["claims"] == [rumor]


@pytest.mark.parametrize(
    ("text", "summary", "edit", "record_edit", "expected"),
    [
        ("A red car waits. A red car waits.", "A red car waits.", ("A red car", "A tan van"), ("A red car", "A tan van"), "A red car waits."),
        ("It took six years. Six years, six years.", "It took six years.", ("six years", "ten years"), ("six years", "ten years"), "It took six years."),
        ("Ruth is 34.", "Ruth is 36.", ("Ruth is 36", "Ruth is 34"), ("Ruth is 36", "Ruth is 34"), "Ruth is 34."),
        ("The clock said 6:50.", "It is 6:50.", ("clock read 6:50", "clock read 6:30"), ("6:50", "6:30"), "It is 6:50."),
    ],
    ids=["short_words", "small_numbers", "only_the_record_is_wrong", "misquoted"],
)
def test_record_says_what_the_text_says(text, summary, edit, record_edit, expected):
    report = {"edits": [_edit(*edit)], "record_edits": [_edit(*record_edit)]}
    prose, record, _ = correct_chapter(text, _record(summary_200=summary), report)
    assert (prose, record["summary_200"]) == (text, expected)


@pytest.mark.self_check
def test_published_record_agrees_with_the_published_text(pg_pool):
    orch, pid = _book([])
    check = json.dumps({"edits": [_edit("Rain.", "Rain, and by the clock in the hall it was 6:30 already.")], "record_edits": [_edit("Rain falls at 6:50", "Rain falls at 6:30")]})
    _write(orch, pid, 1, record={"title": "T", "summary_200": "Rain falls at 6:50."}, check=check)
    assert L1Buffer(pid).get_chapter_summaries()[0]["summary_200"] == "Rain falls at 6:50."
    assert _ledger(pid) == []
