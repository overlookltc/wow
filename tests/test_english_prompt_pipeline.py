"""English prompts, and what each node is told."""
from __future__ import annotations

import json
import re

import pytest

from ai_novel.agents.prompts import PROMPTS, SHARED_RULES, get_prompt
from ai_novel.agents.summary_parser import coerce_chapter_summary
from ai_novel.cli_wizard import InitWizard
from ai_novel.memory.context_assembly import _format_genre_engine, _format_world_codex
from ai_novel.memory.l1_buffer import L1Buffer, closing_excerpt
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.models import BeatSheet, ChapterState, EnhancedDirection
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt
from ai_novel.orchestrator.init_phase import InitPhaseRunner
from tests._pg_helpers import create_project
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, draft, graph_for, new_project, run_graph

_CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def _task(prompt: str) -> dict:
    """The task input a node received."""
    return json.loads(prompt.split("<current_task>\n")[1].split("\n  </current_task>")[0])


def _agent(prompt: str) -> str:
    return re.search(r"Agent \d+", prompt).group(0)


def _tasks(llm: RecordingLLM, agent: str) -> list[dict]:
    return [_task(prompt) for prompt in llm.prompts if _agent(prompt) == agent]


# ── English only ──────────────────────────────────────────────────────

def test_prompts_are_english_and_share_the_same_rules():
    for agent_id in PROMPTS:
        prompt = get_prompt(agent_id)
        assert not _CJK.search(prompt), agent_id
        assert prompt.endswith(SHARED_RULES)
    assert "American English" in SHARED_RULES


def test_project_creation_sends_and_shows_only_english():
    llm = RecordingLLM([
        '{"genre": "mystery", "tone": "dark", "logline": "L", "title_candidates": ["T"]}',
        '{"setting": "a harbor town", "eras": ["The Quiet Years"]}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": ["a brass key"]}',
        '{"protagonist": {"name": "Nora"}, "supporting": [{"name": "Dale"}]}',
    ])
    direction = EnhancedDirection(story_seed="A harbor pilot hears a drowned ship.", genre="Mystery", volume_count=2)
    runner = InitPhaseRunner("book", llm)
    proposal = runner.run(direction)

    assert not _CJK.search(proposal)
    assert not any(_CJK.search(prompt) for prompt in llm.prompts)
    assert not any(_CJK.search(json.dumps(doc.payload, ensure_ascii=False)) for doc in runner.l2.read_all().values())


def test_wizard_asks_and_suggests_in_english(monkeypatch, capsys):
    prompts: list[str] = []
    wizard = InitWizard(lambda prompt: prompts.append(prompt) or "{}")
    wizard.profile.story_seed = "A harbor pilot hears a drowned ship."
    monkeypatch.setattr("builtins.input", lambda prompt="": print(prompt) or "1")
    wizard._print_welcome()
    wizard._stage_2_genre()
    wizard._stage_3_world()
    wizard._stage_4_narrative()
    wizard._stage_5_characters()
    assert wizard.profile.genre == "Mystery" and wizard.profile.sub_genre == "Cozy mystery"
    assert not _CJK.search(capsys.readouterr().out)
    assert prompts and not any(_CJK.search(prompt) for prompt in prompts)


# ── the writer gets the plan, the feedback, and the last draft ────────

def _pov_n4(**extra) -> str:
    return json.dumps({
        "branch_type": "conservative",
        "cliffhanger_type": "threat",
        "cliffhanger_precision": "The lighthouse goes dark.",
        "pov_decision": {"selected_pov": "CHAR_A", "narrative_distance": "medium", **extra},
    })


def _run_with_cast(llm: RecordingLLM) -> None:
    graph = graph_for(llm)
    store = L2Store("p1")
    doc = store.read("Character_Graph")
    doc.payload = {"nodes": [{"char_id": "PROTAG", "name": "Nora"}, {"char_id": "CHAR_A", "name": "Dale"}]}
    store.write(doc)

    graph.invoke(ChapterState(project_id="p1", chapter_seq=4), config={"configurable": {"thread_id": "t"}})


def test_point_of_view_and_ending_reach_dialogue_prose_and_review(pg_pool):
    llm = RecordingLLM([_pov_n4(), *draft(), N8_PASS, N9_PASS, N10])
    _run_with_cast(llm)
    for agent in ("Agent 6", "Agent 7", "Agent 8"):
        assert _tasks(llm, agent)[0]["chapter_brief"] == {
            "chapter_number": 4,
            "pov": {"id": "CHAR_A", "name": "Dale", "narrative_distance": "medium"},
            "ending_type": "threat",
            "ending": "The lighthouse goes dark.",
        }


@pytest.mark.parametrize("enabled", [True, False])
def test_flashback_plan_reaches_the_writer_only_when_enabled(pg_pool, enabled):
    annotation = {"enabled": enabled, "flashback_type": "partial_scene", "story_time": "ten years earlier"}
    llm = RecordingLLM([_pov_n4(flashback_annotation=annotation), *draft(), N8_PASS, N9_PASS, N10])
    _run_with_cast(llm)
    assert _tasks(llm, "Agent 7")[0]["chapter_brief"].get("flashback") == (annotation if enabled else None)


def test_brief_falls_back_to_the_protagonist(pg_pool):
    llm = RecordingLLM(['{"pov_decision": "bad"}', *draft(), N8_PASS, N9_PASS, N10])
    _run_with_cast(llm)
    pov = _tasks(llm, "Agent 7")[0]["chapter_brief"]["pov"]
    assert pov == {"id": "PROTAG", "name": "Nora", "narrative_distance": "close"}


def test_revision_shows_the_writer_the_feedback_and_the_last_draft(pg_pool):
    revise = json.dumps({"verdict": "Revise", "scores": {}, "revision_notes": "Cut the weather in the first paragraph."})
    first_beats = json.dumps({**json.loads(N5), "key_beats": ["Nora finds the key"]})
    llm = RecordingLLM([N4, first_beats, N3, N6, "first draft", revise, *draft("second draft"), N8_PASS, N9_PASS, N10])
    assert run_graph(llm)["n7_prose"] == "second draft"

    first, second = _tasks(llm, "Agent 7")
    assert first["revise_notes"] == [] and "previous_draft" not in first
    assert second["previous_draft"] == "first draft"
    assert any("Cut the weather" in note for note in second["revise_notes"])
    assert any("Cut the weather" in note for note in _tasks(llm, "Agent 6")[1]["revise_notes"])

    plan, replan = _tasks(llm, "Agent 5")
    assert "previous_beat_sheet" not in plan
    assert replan["previous_beat_sheet"]["key_beats"] == ["Nora finds the key"]


def test_unusable_beat_sheet_is_not_offered_as_the_last_version(pg_pool):
    veto = '{"veto_power_exercised": true, "vetoed_beats": [{"beat": "b", "reason": "r"}]}'
    llm = RecordingLLM([N4, "not json", veto, *draft(), N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert "previous_beat_sheet" not in _tasks(llm, "Agent 5")[1]


def test_critic_notes_on_the_prose_reach_the_writer(pg_pool):
    revise = '{"overall_verdict": "Revise", "scores": {"prose_quality": 5}, "revision_notes": "Drop the similes.", "theme_re_anchor": "Return to guilt."}'
    llm = RecordingLLM([N4, *draft("v1"), N8_PASS, revise, *draft("v2"), N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert _tasks(llm, "Agent 7")[1]["revise_notes"] == ["BookCritic: Drop the similes."]


def test_scores_below_the_threshold_keep_the_reviewers_notes(pg_pool):
    graph_for(RecordingLLM())
    store = L2Store("p1")
    doc = store.read("QA_Thresholds")
    doc.payload = {"pacing_hook_min": 6}
    store.write(doc)
    low = '{"verdict": "Pass", "scores": {"pacing_hook": 4}, "revision_notes": "The middle stalls."}'
    llm = RecordingLLM([N4, *draft(), low, *draft(), N8_PASS, N9_PASS, N10])
    from ai_novel.factory.chapter_factory import build_chapter_factory
    from ai_novel.memory.l3_builder import L3Builder

    build_chapter_factory(llm, store, L1Buffer("p1"), L3Builder("p1")).invoke(
        ChapterState(project_id="p1", chapter_seq=1), config={"configurable": {"thread_id": "t"}}
    )
    assert _tasks(llm, "Agent 7")[1]["revise_notes"] == ["BetaReader: below threshold: pacing_hook=4; The middle stalls."]


# ── a revision changes only what it has to ────────────────────────────

def _review(verdict_key: str, scope: object, **extra) -> str:
    return json.dumps({verdict_key: "Revise", "scores": {}, "revision_notes": "Name the guest.", "revision_scope": scope, **extra})


def _order(llm: RecordingLLM) -> list[str]:
    return [_agent(prompt).split()[1] for prompt in llm.prompts]


@pytest.mark.parametrize("scope", ["prose", " Prose "])
def test_text_problems_go_back_to_the_writer_only(pg_pool, scope):
    llm = RecordingLLM([N4, *draft("v1"), _review("verdict", scope), "v2", N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert _order(llm) == ["4", "5", "3", "6", "7", "8", "7", "8", "9", "10"]
    assert result["n7_prose"] == "v2" and result["revise_loop_count"] == 1
    first, second = _tasks(llm, "Agent 7")
    assert "revision_scope" not in first
    assert (second["revision_scope"], second["previous_draft"]) == ("prose", "v1")
    assert second["revise_notes"][-1] == "BetaReader: Name the guest."


@pytest.mark.parametrize("scope", ["plan", "", None, ["prose"], "both"])
def test_plan_or_unclear_scope_goes_back_to_the_beats(pg_pool, scope):
    llm = RecordingLLM([N4, *draft("v1"), _review("verdict", scope), *draft("v2"), N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert _order(llm)[5:11] == ["8", "5", "3", "6", "7", "8"]
    assert _tasks(llm, "Agent 7")[1]["revision_scope"] == "plan"


def test_critic_can_send_the_text_back_and_it_is_reviewed_again(pg_pool):
    llm = RecordingLLM([N4, *draft("v1"), N8_PASS, _review("overall_verdict", "prose"), "v2", N8_PASS, N9_PASS, N10])
    assert run_graph(llm)["n7_prose"] == "v2"
    assert _order(llm) == ["4", "5", "3", "6", "7", "8", "9", "7", "8", "9", "10"]


def test_last_text_fix_gets_one_more_round_but_must_still_pass(pg_pool):
    fix = _review("verdict", "prose")
    llm = RecordingLLM([N4, *draft("v1"), fix, "v2", fix, "v3", fix, "v4", N8_PASS, N9_PASS, N10])
    assert run_graph(llm)["n7_prose"] == "v4"
    assert _order(llm)[4:] == ["7", "8", "7", "8", "7", "8", "7", "8", "9", "10"]


def test_text_revisions_stop_after_the_extra_round(pg_pool):
    fix = _review("verdict", "prose")
    llm = RecordingLLM([N4, *draft("v1"), fix, "v2", fix, "v3", fix, "v4", fix, N9_PASS, N10])
    result = run_graph(llm)
    assert result["revise_loop_count"] == 4 and result["n9_critic_report"] == {}
    assert len(llm.prompts) == 12  # N4 N5 N3 N6, then four rounds of N7 N8


def test_plan_problems_do_not_get_the_extra_round(pg_pool):
    text, plan = _review("verdict", "prose"), _review("verdict", "plan")
    llm = RecordingLLM([N4, *draft("v1"), text, "v2", text, "v3", plan, N9_PASS, N10])
    result = run_graph(llm)
    assert _order(llm)[4:] == ["7", "8", "7", "8", "7", "8"] and result["n9_critic_report"] == {}


def test_veto_while_replanning_keeps_the_plan_scope(pg_pool):
    veto = '{"veto_power_exercised": true, "vetoed_beats": [{"beat": "b", "reason": "r"}]}'
    llm = RecordingLLM([N4, *draft("v1"), _review("verdict", "plan"), N5, veto, *draft("v2"), N8_PASS, N9_PASS, N10])
    assert run_graph(llm)["revise_scope"] == "plan"


_RECORD = '\n[SUMMARY_JSON]\n{"title": "Fog", "key_events": [], "summary_200": "Nora lands."}'


@pytest.mark.parametrize(("scope", "kept"), [("prose", True), ("plan", False)])
def test_record_survives_a_text_revision_that_omits_it(pg_pool, scope, kept):
    second = ["v2"] if scope == "prose" else draft("v2")
    llm = RecordingLLM([N4, *draft("v1" + _RECORD), _review("verdict", scope), *second, N8_PASS, N9_PASS, N10])
    summary = run_graph(llm)["chapter_summary"]
    assert (summary is not None and summary.title == "Fog") is kept


# ── exact facts and the reveal schedule ───────────────────────────────

def test_exact_facts_reach_the_writer(pg_pool):
    beats = json.dumps({**json.loads(N5), "exact_facts": ["The June 12 guest is Tobias Renn."]})
    llm = RecordingLLM([N4, beats, N3, N6, "prose", N8_PASS, N9_PASS, N10])
    run_graph(llm)
    assert _tasks(llm, "Agent 7")[0]["beat_sheet"]["exact_facts"] == ["The June 12 guest is Tobias Renn."]
    assert _tasks(llm, "Agent 8")[0]["beat_sheet"]["exact_facts"] == ["The June 12 guest is Tobias Renn."]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("June 12", ["June 12"]),
        ({"guest": "Tobias Renn"}, ["guest: Tobias Renn"]),
        (["June 12", {"name": "Renn", "room": 7, "note": ""}, None, "  ", "<one fact, stated exactly>"], ["June 12", "name: Renn; room: 7"]),
        (None, []),
        (12, []),
    ],
    ids=["string", "mapping", "mixed_list", "null", "number"],
)
def test_oddly_shaped_facts_do_not_void_the_beat_sheet(value, expected):
    assert BeatSheet(chapter_id="CH_001", structural_role="setup", exact_facts=value).exact_facts == expected


def _run_in_volume(llm: RecordingLLM, volumes: object, seq: int) -> None:
    graph = graph_for(llm)
    store = L2Store("p1")
    doc = store.read("Story_Graph")
    doc.payload = {**doc.payload, "volume_structure": volumes}
    store.write(doc)
    graph.invoke(ChapterState(project_id="p1", chapter_seq=seq), config={"configurable": {"thread_id": "t"}})


def test_planner_and_reviewer_know_the_reveal_schedule(pg_pool):
    held = ["The leaf is a forgery, chapters 7-8"]
    n4 = json.dumps({**json.loads(N4), "held_back": held})
    llm = RecordingLLM([n4, *draft(), N8_PASS, N9_PASS, N10])
    _run_in_volume(llm, [{"volume": 1, "chapters": 14}, {"volume": 2, "chapters": 10}], 16)
    for agent in ("Agent 4", "Agent 5", "Agent 8"):
        assert _tasks(llm, agent)[0]["volume_position"] == {"volume": 2, "chapter_in_volume": 2, "chapters_in_volume": 10}
    assert _tasks(llm, "Agent 5")[0]["n4_decision"]["held_back"] == held
    assert _tasks(llm, "Agent 8")[0]["held_back"] == held
    assert "held_back" not in _tasks(llm, "Agent 7")[0]  # the writer must not learn the answer


@pytest.mark.parametrize("volumes", [[{"volume": 1, "chapters": "about ten"}], "one volume", None])
def test_malformed_volume_plan_does_not_stop_the_chapter(pg_pool, volumes):
    llm = RecordingLLM(['{"held_back": "none"}', *draft(), N8_PASS, N9_PASS, N10])
    _run_in_volume(llm, volumes, 2)
    assert len(llm.prompts) == 8 and _tasks(llm, "Agent 8")[0]["held_back"] == []


def _run_with_premise(llm: RecordingLLM, seq: int, genre: dict) -> None:
    graph = graph_for(llm)
    store = L2Store("p1")
    doc = store.read("Genre_Engine")
    doc.payload = genre
    store.write(doc)
    graph.invoke(ChapterState(project_id="p1", chapter_seq=seq), config={"configurable": {"thread_id": "t"}})


@pytest.mark.parametrize("seq", [1, 3, 4])
def test_opening_chapters_are_planned_and_judged_against_the_premise(pg_pool, seq):
    llm = RecordingLLM([N4, *draft(), N8_PASS, N9_PASS, N10])
    genre = {
        "logline": "The guests signed in after they died.",
        "reader_promise": "clever clues",
        "genre": "mystery",
        "sub_genre": "cozy",
        "pacing_notes": "one clue per chapter",
        "direction": "SECRET DIRECTION",
    }
    _run_with_premise(llm, seq, genre)
    expected_hook = {"logline": "The guests signed in after they died."} if seq <= 3 else None
    expected_promise = {
        "genre": "mystery",
        "sub_genre": "cozy",
        "reader_promise": "clever clues",
        "pacing_notes": "one clue per chapter",
    }
    for agent in ("Agent 4", "Agent 8"):
        task = _tasks(llm, agent)[0]
        assert task.get("book_hook") == expected_hook
        assert task.get("genre_promise") == expected_promise
        assert "direction" not in task["genre_promise"]


def test_missing_premise_is_left_out(pg_pool):
    llm = RecordingLLM([N4, *draft(), N8_PASS, N9_PASS, N10])
    _run_with_premise(llm, 1, {"logline": " ", "reader_promise": ["not text"], "genre": "", "sub_genre": None, "pacing_notes": "  ", "direction": "SECRET"})
    for agent in ("Agent 4", "Agent 8"):
        task = _tasks(llm, agent)[0]
        assert "book_hook" not in task
        assert "genre_promise" not in task


def test_prompts_plan_and_check_what_readers_came_for():
    n4 = get_prompt("narrative-designer")
    assert "`genre_promise`" in n4 and "**Give readers what they came for.**" in n4 and '"promise_step":' in n4
    n5 = get_prompt("plot-architect")
    assert "`promise_step`" in n5 and "**What readers came for**" in n5
    n8 = get_prompt("beta-reader")
    assert "`genre_promise`" in n8 and "**What readers came for**" in n8 and "score `pacing_hook` 5 or lower" in n8
    assert "Never ask for anything in `held_back` to come sooner" in n8 and "a small true step is enough" in n8


def test_prompts_make_romance_pull_felt_without_affecting_other_genres():
    n4 = get_prompt("narrative-designer")
    assert "Pull is not trust" in n4
    assert "in spite of good sense" in n4
    assert "changes how they feel about that person" in n4
    assert "what we now know, or now doubt" in n4
    assert "When `genre_promise` is a romance" in n4

    n5 = get_prompt("plot-architect")
    assert "moment of pull its own space" in n5
    assert "nothing to do with the task" in n5

    n7 = get_prompt("editor")
    assert "slow down and stay there" in n7
    assert "want something they should not" in n7

    n8 = get_prompt("beta-reader")
    assert "Trust or teamwork alone does not count" in n8
    assert "one charged moment is enough" in n8


def test_prompts_ask_for_feeling_and_appearance():
    n3_init = get_prompt("character-psychologist-init")
    assert "`appearance`" in n3_init and n3_init.count('"appearance":') == 2
    n5 = get_prompt("plot-architect")
    assert "from their `appearance` in `exact_facts`" in n5
    assert "People need sleep, food, and warmth." in n5
    n7 = get_prompt("editor")
    assert "**Make the reader feel it.**" in n7
    assert "coat and a pair of hands" in n7
    assert "not only arithmetic" in n7
    assert "Never explain a moment you have just shown." in n7
    n8 = get_prompt("beta-reader")
    assert "explained emotion" not in n8 and "announced instead of earned" not in n8
    n9 = get_prompt("book-critic")
    assert "**Felt, not reported**" in n9 and "score `emotional_impact` 5 or lower" in n9


def test_early_reveal_is_a_reason_for_the_next_attempt():
    report = {"verdict": "Reject", "scores": {}, "early_reveal_alert": "The forgery is proved in chapter 2."}
    outcome = evaluate_attempt({"n7_prose": "text", "n8_beta_report": report})
    assert outcome["reasons"][0].startswith("Reveal used too early") and "forgery" not in str(outcome["reasons"])


# ── continuity between chapters ───────────────────────────────────────

def test_closing_excerpt_keeps_the_end_and_starts_cleanly():
    assert closing_excerpt("Short chapter.\n") == "Short chapter."
    paragraphs = [f"Paragraph {n} says something plain." for n in range(200)]
    excerpt = closing_excerpt("\n\n".join(paragraphs))
    assert excerpt.endswith(paragraphs[-1]) and excerpt.startswith("Paragraph ")
    assert 1250 <= len(excerpt) <= 2500
    sentences = closing_excerpt(" ".join(paragraphs))
    assert sentences.startswith("Paragraph ") and sentences.endswith(paragraphs[-1])
    assert closing_excerpt("x" * 9000) == "x" * 2500  # nothing to cut at


def test_next_chapter_continues_from_the_end_of_the_last(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=3)
    prose = "# Chapter 1: Fog\n\nOPENING LINE.\n\n" + "Middle of the chapter.\n\n" * 400 + "CLOSING LINE."
    orch.llm = RecordingLLM([N4, *draft(prose), N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))

    orch.llm = llm = RecordingLLM([N4, *draft("second"), N8_PASS, N9_PASS, N10])
    orch.run_chapter_for_project(pid, 2)
    history = next(p for p in llm.prompts if _agent(p) == "Agent 7").split("<recent_prose>")[1].split("</recent_prose>")[0]
    assert "CLOSING LINE." in history and "OPENING LINE." not in history


# ── world and genre details ───────────────────────────────────────────

def test_agents_see_the_whole_world():
    text = _format_world_codex({
        "setting": "a harbor town", "geography_ecology": "tidal flats", "society_power_structure": "pilot families rule",
        "historical_echoes": "the 1911 wreck", "eras": ["The Quiet Years"], "threats": ["silt"],
        "magic_system_or_tech_level": "radio and steam", "active_locations": ["the light station"],
        "dynamic_ecology": {"evolution_rule": "the channel moves", "feedback_loops": ["dredging feeds storms"]},
        "spatial_topology": {
            "distance_matrix": [
                {"from": "Town", "to": "Light", "travel_time": "2 hours", "climate_shift": "fog"},
                {"from": "Town", "to": "City", "travel_time": "a day", "climate_shift": ""},
                "junk", {"from": "Town"},
            ],
            "collision_detection_rules": "pilots settle it at sea",
        },
    })
    for detail in (
        "tidal flats", "pilot families rule", "the 1911 wreck", "The Quiet Years", "silt", "radio and steam",
        "the light station", "the channel moves", "dredging feeds storms", "Town to Light: 2 hours (fog)",
        "Town to City: a day", "pilots settle it at sea",
    ):
        assert detail in text
    assert "junk" not in text


def test_agents_see_the_authors_direction_and_genre_promises():
    text = _format_genre_engine({
        "genre": "mystery", "direction": "a pilot hears a drowned ship", "pov": "first person", "tense": "past",
        "reader_promise": "slow dread", "cliffhanger_types": ["quiet reveal"], "chapter_hook_template": None,
    })
    for detail in ("a pilot hears a drowned ship", "first person", "Tense: past", "slow dread", "quiet reveal"):
        assert detail in text
    assert "None" not in text


# ── rest chapters ─────────────────────────────────────────────────────

def _commit_with_tension(orch, pid: str, seq: int, values: tuple[int, ...]) -> None:
    keys = ("opening_beat", "inciting_incident", "development", "climax", "resolution")
    beats = json.dumps({**json.loads(N5), "tension_profile": {f"{k}_tension": v for k, v in zip(keys, values)}})
    orch.llm = RecordingLLM([N4, beats, N3, N6, f"chapter {seq}", N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))


def test_three_peak_chapters_force_a_rest_that_can_be_satisfied(pg_pool):
    orch, pid = new_project()
    orch.confirm_project(pid, preferred_time_window=None, max_chapters_per_day=9)

    def rest_due() -> bool:
        return bool(orch._projects.get(pid).quality_gate.get("breathing_time_required"))

    for seq in (1, 2):
        _commit_with_tension(orch, pid, seq, (3, 5, 7, 9, 5))
        assert not rest_due()
    _commit_with_tension(orch, pid, 3, (3, 5, 7, 9, 5))
    assert rest_due()

    _commit_with_tension(orch, pid, 4, (1, 2, 2, 3, 1))
    assert not rest_due()
    assert any("BREATHING CHAPTER REQUIRED" in note for note in _tasks(orch.llm, "Agent 7")[0]["revise_notes"])


def test_calmer_chapter_breaks_the_run_of_peaks(pg_pool):
    create_project("book")
    tracker = TensionTracker("book")
    verdicts = [tracker.update(6, n, chapter_peak=peak)["verdict"] for n, peak in enumerate((9, 9, 7, 9, 9, 9), 1)]
    assert [v == "FORCE_BREATHE" for v in verdicts] == [False, False, False, False, False, True]


# ── copied template values ────────────────────────────────────────────

def test_copied_placeholders_do_not_become_story_facts():
    template = json.loads(PROMPTS["editor"].split("```json\n")[1].split("\n```")[0])
    summary, _ = coerce_chapter_summary(template, "CH_003")
    assert summary.title == "" and summary.summary_200 == ""
    changes = summary.state_changes
    assert (changes.character_deltas, changes.location_deltas, changes.seed_deltas) == ([], [], [])
    assert summary.unresolved_threads == [] and summary.new_elements == []
