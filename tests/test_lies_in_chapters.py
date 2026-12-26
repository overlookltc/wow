"""A planned lie travels from the book plan through three chapters without leaking its truth."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import PROMPTS, get_prompt
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.orchestrator.app import NovelOrchestrator
from tests.test_chapter_retry import INIT, N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM
from tests.test_english_prompt_pipeline import _task, _tasks
from tests.test_lie_ledger import lie

TRUTH = "He took the mail run at 7:10."
REVIEW = json.loads(N8_PASS)


def _book(lies: object) -> tuple[NovelOrchestrator, str]:
    story = {**json.loads(INIT[2]), "lies": lies}
    orch = NovelOrchestrator(RecordingLLM([INIT[0], INIT[1], json.dumps(story), INIT[3]]))
    pid = orch.init_project("lie novel")
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)
    return orch, pid


def _write(orch: NovelOrchestrator, pid: str, seq: int, *, record: dict | None = None, checks: object = None, check: str | None = None) -> RecordingLLM:
    prose = f"# Chapter {seq}: T\n\nOwen spoke.\n\nWilla listened at 6:50.\n\nA door shut.\n\nRain."
    if record is not None:
        prose += "\n[SUMMARY_JSON]\n" + json.dumps(record)
    replies = [N4, N5, N3, N6, prose, *([check] if check else []), json.dumps({**REVIEW, "lie_checks": checks}), N9_PASS, N10]
    orch.llm = llm = RecordingLLM(replies)
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    return llm


def _ledger(pid: str) -> list[dict]:
    return L2Store(pid).read_payload("Story_Graph")["lie_ledger"]


def _groups(llm: RecordingLLM, agent: str) -> dict:
    return _tasks(llm, agent)[0].get("lies", {})


def test_plan_becomes_a_checked_ledger(pg_pool):
    _, pid = _book([lie(), lie(clues=[])])
    story = L2Store(pid).read_payload("Story_Graph")
    assert [entry["lie_id"] for entry in story["lie_ledger"]] == ["LIE_001"] and "lies" not in story


def test_lie_runs_its_course_over_three_chapters(pg_pool):
    orch, pid = _book([lie()])
    seen = []
    for seq in (1, 2, 3):
        llm = _write(orch, pid, seq)
        seen.append({agent: sorted(_groups(llm, agent)) for agent in ("Agent 4", "Agent 5", "Agent 3", "Agent 6", "Agent 7", "Agent 8")})
    for groups, chapter in zip((["tell"], ["clue", "standing"], ["expose"]), seen):
        assert all(value == groups for value in chapter.values())
    entry = _ledger(pid)[0]
    assert (entry["told_in"], entry["clues"][0]["shown_in"], entry["exposed_in"]) == (1, 2, 3)
    assert "lies" not in _tasks(_write(orch, pid, 4), "Agent 7")[0]


def test_everyday_fact_reaches_every_agent_before_the_clue(pg_pool):
    orch, pid = _book([lie(clues=[{"chapter": 2, "detail": "O.K. in green.", "setup": {"chapter": 1, "detail": "Green chalk."}}])])
    seen = []
    for seq, checks in ((1, {"LIE_001:setup1": "missing"}), (2, None), (3, None)):
        llm = _write(orch, pid, seq, checks=checks)
        seen.append([sorted(_groups(llm, agent)) for agent in ("Agent 4", "Agent 5", "Agent 3", "Agent 6", "Agent 7", "Agent 8")])
    for groups, chapter in zip((["setup", "tell"], ["setup", "standing"], ["clue", "standing"]), seen):
        assert all(value == groups for value in chapter)
    clue = _ledger(pid)[0]["clues"][0]
    assert (clue["setup"]["shown_in"], clue["shown_in"]) == (2, 3)


@pytest.mark.parametrize("agent", ["narrative-designer", "plot-architect", "character-psychologist", "dialog-specialist", "editor", "self-check", "beta-reader"])
def test_every_agent_that_gets_lies_knows_what_a_setup_is(agent):
    assert "`setup`" in get_prompt(agent)


def test_agents_who_write_an_exposure_make_the_liar_give_ground_slowly():
    for agent, rule in (("plot-architect", "hold to the story first"), ("dialog-specialist", "does not confess at the first question"),
                        ("editor", "never recites the whole truth in one speech")):
        assert rule in get_prompt(agent)


def test_main_character_is_never_plainly_slow():
    # "Turns past it without pausing" in a beat sheet made a careful narrator look blind.
    assert "take a step of thought" in get_prompt("narrative-designer-init")
    assert "what has their attention" in get_prompt("narrative-designer")
    for agent, rule in (("plot-architect", "Do not write that they ignore it"), ("plot-architect", "The main character keeps up"),
                        ("editor", "Do not write that they ignore it"), ("editor", "Let the reader hear them think"),
                        ("beta-reader", "never what the clash means")):
        assert rule in get_prompt(agent), (agent, rule)


def test_clue_that_plainly_clashes_gets_a_wrong_explanation():
    # A flat ban on reacting made a narrator square a notice while the page beside it broke someone's story.
    for agent, rule in (("narrative-designer", "`clue_readings`"), ("plot-architect", "`clue_readings`"),
                        ("editor", "one whose beat says what the character takes it for"),
                        ("self-check", "or a reading in its beat"), ("beta-reader", "reaction that the beat gives to a clue"),
                        ("beta-reader", "sensible wrong explanation")):
        assert rule in get_prompt(agent), (agent, rule)


def test_every_chapter_moves_and_none_is_staged_twice():
    for agent, rules in (("narrative-designer", ("**Give the chapter a `turn`.**", "**Answer the last chapter.**", "**Do not stage the same thing twice.**")),
                         ("plot-architect", ("It is `n4_decision.turn`", "**Nothing twice**")),
                         ("dialog-specialist", ("instead of saying it again in other words",)),
                         ("beta-reader", ("**Movement**", "**Seen before**"))):
        assert all(rule in get_prompt(agent) for rule in rules), agent


def test_main_character_leads_the_chapter():
    for agent, rule in (
        ("narrative-designer", "**Send the main character after something.**"),
        ("narrative-designer", '"goal":'),
        ("plot-architect", "**The main character leads**"),
        ("plot-architect", "n4_decision.goal"),
        ("beta-reader", "**Who leads**"),
    ):
        assert rule in get_prompt(agent), (agent, rule)


def test_main_character_does_not_play_dumb():
    for agent, rule in (
        ("narrative-designer", "**Keep what must wait out of reach.**"),
        ("narrative-designer", "Never put it in their hands"),
        ("narrative-designer", "opposite of what they told"),
        ("plot-architect", "stays out of the main character's reach"),
        ("plot-architect", "shows what made them see it"),
        ("beta-reader", "no excuse makes up for it"),
        ("beta-reader", "opposite of what they told"),
    ):
        assert rule in get_prompt(agent), (agent, rule)


def test_characters_speak_only_of_what_they_know():
    assert "**Who knows what**" in get_prompt("plot-architect")
    assert "part of a hidden truth, leave it off this sheet" in get_prompt("plot-architect")
    assert "only of what they saw or were told" in get_prompt("beta-reader")


def test_lies_and_clues_read_naturally():
    for agent, rule in (
        ("narrative-designer-init", "Write `claim` as reported speech"),
        ("narrative-designer-init", "best-known date, number, or name off a clue"),
        ("narrative-designer", "Never argue that it has nothing to do with"),
        ("narrative-designer", "or what they do about it"),
        ("plot-architect", "write it in reported speech as"),
        ("plot-architect", "or what they do about it"),
        ("editor", "never argues why the detail does not matter"),
        ("editor", "or what they do about it"),
        ("self-check", "may explain away or act on a `clue`"),
        ("beta-reader", "argue why the detail does not matter"),
        ("beta-reader", "Never ask for it to be cut or softened"),
    ):
        assert rule in get_prompt(agent), (agent, rule)


def test_dialogue_uses_short_everyday_names():
    assert "name a thing the short way" in get_prompt("dialog-specialist")
    assert '"that night"' in get_prompt("dialog-specialist")
    assert "Nobody says a full date" in get_prompt("editor")


def test_book_plan_spreads_clues_and_keeps_private_things_private():
    prompt = get_prompt("narrative-designer-init")
    assert "at most two steps" in prompt and "do not display it to customers" in prompt


def test_clues_stay_off_main_characters_own_trade_and_belongings():
    n4_init = get_prompt("narrative-designer-init")
    assert "main character's own clothes, tools, or body" in n4_init
    assert "what the main character knows best" in n4_init

    n4 = get_prompt("narrative-designer")
    assert "Mind the order." in n4
    assert "proof that someone did harm" in n4
    assert "before that discovery, or well away from it" in n4

    n8 = get_prompt("beta-reader")
    assert "Never ask for it to be cut or softened" in n8
    assert "worse than a clue that is a little too plain" in n8


@pytest.mark.self_check
def test_planners_notes_on_the_turn_and_the_clues_stop_at_the_beat_sheet(pg_pool, monkeypatch):
    # They are written by an agent that knows the truth.
    plan = {
        **json.loads(N4),
        "goal": "GOAL-NOTE",
        "turn": "TURN-NOTE",
        "promise_step": "PROMISE-NOTE",
        "clue_readings": [{"item_id": "LIE_001:clue1", "reading": "READING-NOTE"}],
    }
    monkeypatch.setitem(globals(), "N4", json.dumps(plan))
    orch, pid = _book([lie()])
    llm = _write(orch, pid, 1, check=json.dumps({"problems": [], "edits": []}))
    by_agent = {}
    for prompt in llm.prompts:
        name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1][0]
        by_agent[name] = prompt
    assert {"3", "5", "6", "7", "8", "9", "check"} <= by_agent.keys()
    for note in ("GOAL-NOTE", "TURN-NOTE", "PROMISE-NOTE", "READING-NOTE"):
        told = {name for name, prompt in by_agent.items() if note in prompt}
        assert told == {"5"}, note
    for name in ("3", "6", "7", "8", "9", "check"):
        assert "promise_step" not in by_agent[name]
        assert "clue_readings" not in by_agent[name]


def test_clue_reaction_and_earlier_notes_rules():
    n4 = get_prompt("narrative-designer")
    assert "A seed that hints at a lie counts as a `clue` here" in n4
    assert "What they get wrong is the reason" in n4
    assert "Never put any part of the truth into the reason" in n4
    assert "Never set it beside the date, name, or place it touches" in n4

    n5 = get_prompt("plot-architect")
    assert "The one exception is a contradiction that a reading in `clue_readings`" in n5

    n7 = get_prompt("editor")
    assert "up to three when the beat has them notice a contradiction" in n7
    assert "Word each wrong guess differently" in n7
    assert "- `recent_prose`: the closing passage of the previous chapter. Continue from it in time, place, and mood." in n7
    assert "— apart from a contradiction in the beat —" not in n7
    assert ", apart from a contradiction in the beat," in n7
    assert [agent for agent, text in PROMPTS.items() if "earlier_notes" in text] == ["beta-reader"]

    n8 = get_prompt("beta-reader")
    assert "`earlier_notes`" in n8
    assert "Three exceptions:" in n8
    assert "Ask for the same `setup` or `clue` to be made quieter only once." in n8


@pytest.mark.self_check
def test_earlier_notes_only_carry_beta_feedback_and_only_reach_beta_reader(pg_pool):
    from ai_novel.factory.chapter_factory import build_chapter_factory
    from ai_novel.models import ChapterState

    orch, pid = _book([lie()])
    store = L2Store(pid)
    l1 = L1Buffer(pid)
    l3 = L3Builder(pid)
    nothing = json.dumps({"problems": [], "edits": []})
    veto = json.dumps({"veto_power_exercised": True, "vetoed_beats": [{"beat": "B1", "reason": "veto-note"}]})
    revise = json.dumps({
        **REVIEW,
        "verdict": "Revise",
        "revision_scope": "plan",
        "revision_notes": "Quiet the clue in scene 2.",
    })
    llm = RecordingLLM([
        N4, N5, veto, N5, N3, N6, "draft1", nothing, revise,
        N5, N3, N6, "draft2", nothing, json.dumps(REVIEW), N9_PASS, N10,
    ])
    initial = ChapterState(
        project_id=pid,
        chapter_seq=1,
        revise_notes=["BookCritic: fix tone", "HARD CONSTRAINT: keep calm"],
    )
    build_chapter_factory(llm, store, l1, l3).invoke(initial, config={"configurable": {"thread_id": "t-earlier"}})

    beta_tasks = [_task(prompt) for prompt in llm.prompts if "You are Agent 8" in prompt]
    assert len(beta_tasks) == 2
    assert "earlier_notes" not in beta_tasks[0]
    assert beta_tasks[1]["earlier_notes"] == ["Quiet the clue in scene 2."]

    for prompt in llm.prompts:
        if prompt.startswith(get_prompt("self-check")):
            assert "earlier_notes" not in prompt
        elif "You are Agent 8" not in prompt:
            assert "earlier_notes" not in _task(prompt)


def test_plan_gives_the_substance_of_speech_and_the_dialogue_its_words():
    assert "never a line in quotation marks" in get_prompt("plot-architect")
    assert "`claim` gives the substance of a lie, not its wording" in get_prompt("dialog-specialist")
    assert "Keep its substance, in that person's own words" in get_prompt("editor")
    assert "A `tell` is on the page when its substance is, in any words." in get_prompt("beta-reader")


def test_critic_speaks_for_the_reader_without_asking_for_answers():
    prompt = get_prompt("book-critic")
    assert "can the reader see what pulls each way before it happens" in prompt
    assert "never for the true answer" in prompt


def test_planner_and_self_check_mind_how_everyday_things_work():
    assert "Everyday machines, documents, and offices work as they do in life" in get_prompt("plot-architect")
    assert "machines, documents, and offices behave as they do in life" in get_prompt("self-check")


@pytest.mark.self_check
@pytest.mark.parametrize("setup", [None, {"chapter": 1, "detail": "Green chalk."}])
def test_hidden_truth_never_reaches_the_agents_who_write(pg_pool, setup):
    motive = lie()["motive"]
    orch, pid = _book([lie(clues=[{"chapter": 2, "detail": "A 7:10 ticket stub.", "setup": setup}])])
    nothing = json.dumps({"problems": [], "edits": []})
    for seq in (1, 2, 3):
        llm = _write(orch, pid, seq, check=nothing)
        by_agent = {}
        for prompt in llm.prompts:
            name = "check" if prompt.startswith(get_prompt("self-check")) else prompt.split("You are Agent ")[1][0]
            by_agent[name] = prompt
        assert all(TRUTH in by_agent[name] and motive in by_agent[name] for name in "458")
        assert all((TRUTH in by_agent[name]) == (seq == 3) for name in ("3", "6", "7", "check"))
        assert all((motive in by_agent[name]) == (seq == 3) for name in ("3", "6", "7", "check"))


def test_step_the_reviewer_missed_stays_due(pg_pool):
    orch, pid = _book([lie()])
    _write(orch, pid, 1, checks={"LIE_001:tell": "missing"})
    assert _ledger(pid)[0]["told_in"] is None
    assert sorted(_groups(_write(orch, pid, 2), "Agent 7")) == ["tell"]


def test_book_without_lies_is_told_nothing_about_them(pg_pool):
    orch, pid = _book([])
    llm = _write(orch, pid, 1)
    assert all("lies" not in _task(prompt) for prompt in llm.prompts)
    assert _ledger(pid) == []


def test_older_book_without_a_ledger_still_runs(pg_pool):
    orch, pid = _book([])
    store = L2Store(pid)
    doc = store.read("Story_Graph")
    del doc.payload["lie_ledger"]
    store.write(doc)
    _write(orch, pid, 1)
    assert "lie_ledger" not in store.read_payload("Story_Graph")


def test_claims_reach_later_chapters_as_claims(pg_pool):
    orch, pid = _book([])
    record = {"title": "T", "summary_200": "Owen says he took the late boat.", "claims": [{"speaker": "Owen", "claim": "I took the late boat."}]}
    _write(orch, pid, 1, record=record)
    assert "Owen claims, unproven: I took the late boat." in _write(orch, pid, 2).prompts[0]
    [saved] = L1Compressor(pid).get_leveled_history()["level0_full"][:1]
    assert saved["claims"] == [{"speaker": "Owen", "claim": "I took the late boat."}]
    hits = [hit for hit in L3Builder(pid).search("late boat", top_k=20) if hit["partition"] == "claims"]
    assert [hit["text"] for hit in hits] == ["Owen claims, unproven: I took the late boat."]


def test_claims_survive_when_history_is_shortened(pg_pool):
    orch, pid = _book([])
    _write(orch, pid, 1, record={"summary_200": "s", "claims": [{"speaker": "Owen", "claim": "c"}]})
    for seq in range(2, 8):
        _write(orch, pid, seq, record={"summary_200": "s"})
    assert L1Compressor(pid).get_leveled_history()["level1_summaries"] == [
        {"chapter_id": "CH_001", "summary": "s", "claims": [{"speaker": "Owen", "claim": "c"}]},
        {"chapter_id": "CH_002", "summary": "s"},
    ]


@pytest.mark.self_check
def test_self_check_corrects_the_text_and_its_record_together(pg_pool):
    orch, pid = _book([])
    fix = json.dumps({"edits": [{"find": "listened at 6:50", "replace": "listened at 6:30"}],
                      "record_edits": [{"find": "6:50", "replace": "6:30"}, {"find": "nowhere", "replace": "x"}]})
    llm = _write(orch, pid, 1, record={"title": "T", "summary_200": "Willa listens at 6:50."}, check=fix)
    assert "Willa listens at 6:50." in llm.prompts[5]
    [saved] = L1Buffer(pid).get_chapter_summaries()
    assert saved["summary_200"] == "Willa listens at 6:30." and saved["title"] == "T"
    with pg_pool.connection() as conn:
        content = conn.execute("SELECT content FROM chapters WHERE project_id = %s", (pid,)).fetchone()["content"]
    assert "6:30" in content and "6:50" not in content
