"""A chapter that is not all in English goes back to the writer, and a stray sign does not stop a book."""
from __future__ import annotations

import json

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.factory.language_check import MAX_FOREIGN_CHARS, count_foreign, foreign_passages, in_english
from ai_novel.interact.service import InteractService
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import BeatSheet, ChapterSummary
from ai_novel.orchestrator.app import MAX_CHAPTER_ATTEMPTS, evaluate_attempt
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, draft, manifest, new_project, run_graph
from tests.test_english_prompt_pipeline import _order, _review, _tasks
from tests.test_lie_ledger import lie
from tests.test_lies_in_chapters import TRUTH, _book

CHINESE = "Nora stops. 她听见门外有脚步声，于是把灯关了。 Then she waits."
ENGLISH = "Nora stops. She hears footsteps outside and turns off the lamp. Then she waits."
SIGN = "The tattoo reads 平安. Nora looks away."


def _with_record(prose: str, **record) -> str:
    return f"{prose}\n[SUMMARY_JSON]\n{json.dumps({'title': 'Fog', 'summary_200': 'Nora waits.', **record}, ensure_ascii=False)}"


# ── what counts ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Zoë left the café, naïve as ever.", "“It’s late—go,” she said… ‘No.’", "9.30 – 10° → ½ € © 😀 †", "", None, 7, "Ωμέγα и мир",
])
def test_accents_and_typography_are_not_foreign_text(text):
    assert count_foreign(text) == 0 and foreign_passages(text) == []


@pytest.mark.parametrize(("text", "count"), [("说 no", 1), ("かな and カナ", 4), ("한국", 2), ("Wait，she said。", 2), ("Ｎｏ", 2), ("𠀋", 1)])
def test_chinese_japanese_and_korean_text_is_found(text, count):
    assert count_foreign({"a": [text]}) == count


def test_passages_show_where_to_look_and_stay_few():
    [passage] = foreign_passages(f"{'x' * 90} She said 再见 and left. {'y' * 90}")
    assert "She said 再见 and left." in passage and len(passage) < 60
    assert len(foreign_passages([f"{n} 字" for n in range(50)])) == 5


# ── back to the writer ────────────────────────────────────────────────

def test_english_chapter_is_written_once(pg_pool):
    llm = RecordingLLM([N4, *draft("Zoë left the café—“late,” she said."), N8_PASS, N9_PASS, N10])
    assert evaluate_attempt(run_graph(llm)) == {"passed": True}
    assert _order(llm) == ["4", "5", "3", "6", "7", "8", "9", "10"]


@pytest.mark.parametrize("first", [CHINESE, _with_record(ENGLISH, summary_200="诺拉在门口等待。"), f"# Chapter 1: 雾\n\n{ENGLISH}"])
def test_foreign_text_goes_back_to_the_writer_before_any_review(pg_pool, first):
    llm = RecordingLLM([N4, *draft(first), _with_record(ENGLISH), N8_PASS, N9_PASS, N10])
    result = run_graph(llm)
    assert _order(llm) == ["4", "5", "3", "6", "7", "7", "8", "9", "10"]
    task = _tasks(llm, "Agent 7")[1]
    assert task["revision_scope"] == "prose" and task["previous_draft"] == first.split("\n[SUMMARY_JSON]")[0]
    note = task["revise_notes"][-1]
    assert note.startswith("Language: ") and count_foreign(note) > 0
    assert (result["n7_prose"], result["chapter_summary"].summary_200) == (ENGLISH, "Nora waits.")
    assert evaluate_attempt(result) == {"passed": True}


def test_language_fix_leaves_the_reviewers_their_revisions(pg_pool):
    revise = _review("verdict", "prose")
    llm = RecordingLLM([
        N4, *draft(CHINESE), ENGLISH, revise, CHINESE, ENGLISH, revise, ENGLISH, revise, ENGLISH, N8_PASS, N9_PASS, N10,
    ])
    result = run_graph(llm)
    assert _order(llm) == ["4", "5", "3", "6", "7", "7", "8", "7", "7", "8", "7", "8", "7", "8", "9", "10"]
    assert result["revise_loop_count"] == 3 and evaluate_attempt(result) == {"passed": True}


def test_planned_title_that_is_not_english_gives_way_to_the_writers(pg_pool):
    orch, pid = new_project()
    beats = json.dumps({**json.loads(N5), "chapter_title": "雨夜"})
    orch.llm = llm = RecordingLLM([N4, beats, N3, N6, _with_record(ENGLISH), N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    assert ChapterRepository().get(pid, 1).title == "Fog" and len(llm.prompts) == 8


# ── when the writer does not fix it ───────────────────────────────────

def test_a_sign_the_story_keeps_does_not_stop_the_book(pg_pool):
    orch, pid = new_project()
    orch.llm = llm = RecordingLLM([N4, *draft(SIGN), SIGN, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    assert ChapterRepository().get(pid, 1).content == SIGN and manifest(pid).status == "serializing"
    assert llm.responses == []


def test_record_that_stays_foreign_is_rebuilt_and_the_chapter_kept(pg_pool):
    orch, pid = new_project()
    beats = json.dumps({**json.loads(N5), "key_beats": ["Nora hears footsteps"]})
    bad = _with_record(ENGLISH, summary_200="诺拉在门口等待，然后把灯关掉。")
    orch.llm = RecordingLLM([N4, beats, N3, N6, bad, bad, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    [saved] = L1Buffer(pid).get_chapter_summaries()
    assert saved["summary_200"] == "Nora hears footsteps." and ChapterRepository().get(pid, 1).content == ENGLISH


def test_chapter_that_stays_foreign_is_written_again_without_a_review(pg_pool):
    assert count_foreign(CHINESE) > MAX_FOREIGN_CHARS
    orch, pid = new_project()
    orch.llm = llm = RecordingLLM([N4, *draft(CHINESE), CHINESE, N4, *draft(ENGLISH), N8_PASS, N9_PASS, N10])
    result = orch.run_chapter_for_project(pid, 1)
    assert result["n7_prose"] == ENGLISH and manifest(pid).status == "serializing"
    assert _order(llm) == ["4", "5", "3", "6", "7", "7"] + ["4", "5", "3", "6", "7", "8", "9", "10"]
    assert "Last attempt was rejected by the language check" in _tasks(llm, "Agent 4")[1]["revise_notes"][0]


def test_book_stops_with_the_reason_when_every_attempt_is_foreign(pg_pool):
    orch, pid = new_project()
    orch.llm = RecordingLLM([N4, *draft(CHINESE), CHINESE] * MAX_CHAPTER_ATTEMPTS)
    orch.run_chapter_for_project(pid, 1)
    project = manifest(pid)
    failures = project.quality_gate["failed_attempts"]
    assert project.status == "suspended" and [f["reviewer"] for f in failures] == ["the language check"] * MAX_CHAPTER_ATTEMPTS
    assert "are not in English" in failures[0]["reasons"][0]


def test_a_sign_shown_again_and_again_counts_once(pg_pool):
    prose = "The sign reads 平安药房. Nora goes in. Later she passes 平安药房 again and dreams of 平安药房."
    result = run_graph(RecordingLLM([N4, *draft(prose), prose, N8_PASS, N9_PASS, N10]))
    assert result["n7_prose"] == prose and evaluate_attempt(result) == {"passed": True}


def test_draft_put_into_english_is_checked_like_a_new_one(pg_pool, monkeypatch):
    checks: list[str] = []
    monkeypatch.setattr("ai_novel.agents.nodes._ask_self_check", lambda _llm, prompt: checks.append(prompt) or "{}")
    llm = RecordingLLM([N4, *draft(CHINESE), ENGLISH, _review("verdict", "prose"), ENGLISH, N8_PASS, N9_PASS, N10])
    run_graph(llm)
    checked = [prompt.split("<draft>\n")[1].split("\n</draft>")[0] for prompt in checks]
    assert checked == [CHINESE, ENGLISH]


# ── what readers and later chapters get ───────────────────────────────

PLAN = {**json.loads(N5), "key_beats": ["诺拉在门口听见脚步声", "Nora hears footsteps"]}
CHOICE = {"has_plot_choice": True, "plot_choice": {"question": "Open the door?", "option_a": "Open it", "option_b": "Run"}}


def _publish(plan: dict, *writer: str):
    orch, pid = new_project()
    orch.llm = llm = RecordingLLM([N4, json.dumps(plan), N3, N6, *writer, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    assert llm.responses == []
    [saved] = L1Buffer(pid).get_chapter_summaries()
    return pid, ChapterRepository().get(pid, 1), saved


@pytest.mark.parametrize(("title", "published", "heading"), [("Fog", "Fog", "# Chapter 1: Fog"), ("雨夜归人", "Chapter 1", "# Chapter 1")])
def test_no_title_is_published_in_another_script(pg_pool, title, published, heading):
    page = _with_record(f"# Chapter 1: 雨夜归人\n\n{ENGLISH}", title=title)
    _, chapter, saved = _publish({**PLAN, "chapter_title": "雨夜归人"}, page, page)
    assert (chapter.title, chapter.content) == (published, f"{heading}\n\n{ENGLISH}")
    assert count_foreign(saved) == 0


def test_missing_record_is_not_rebuilt_from_foreign_beats(pg_pool, caplog):
    pid, _, saved = _publish(PLAN, ENGLISH)
    assert saved["summary_200"] == "Nora hears footsteps." and [e["outcome"] for e in saved["key_events"]] == ["Nora hears footsteps"]
    assert "left out what was not in English in n5_beat_sheet" in caplog.text
    assert not any(count_foreign(hit["text"]) for hit in L3Builder(pid).search("Nora", top_k=20))


def test_record_loses_only_the_fields_that_stay_foreign(pg_pool):
    page = _with_record(
        ENGLISH, summary_200="Nora waits by the door.", unresolved_threads=["谁在门外走来走去没有人知道答案", "Who is outside?"],
        claims=[{"speaker": "Dale", "claim": "He was home all night."}, {"speaker": "Dale", "claim": "他整晚都在家"}],
        state_changes={"seed_deltas": [{"id": "SED_001", "old_status": "planted", "new_status": "hinted", "note": "脚步声"}]},
    )
    _, _, saved = _publish(PLAN, page, page)
    assert saved["summary_200"] == "Nora waits by the door." and saved["unresolved_threads"] == ["Who is outside?"]
    assert [claim["claim"] for claim in saved["claims"]] == ["He was home all night."]
    assert saved["state_changes"]["seed_deltas"] == [{"id": "SED_001", "old_status": "planted", "new_status": "hinted", "note": ""}]


@pytest.mark.parametrize(("changes", "asked"), [({}, True), ({"question": "要开门吗？"}, False), ({"option_b": "逃跑"}, False)])
def test_plot_choice_is_asked_in_english_or_not_at_all(pg_pool, changes, asked):
    pid, _, _ = _publish({**PLAN, **CHOICE, "plot_choice": {**CHOICE["plot_choice"], **changes}}, ENGLISH)
    assert [choice.question for choice in InteractService().list_plot_choices(pid)] == (["Open the door?"] if asked else [])


def test_foreign_hint_gives_way_to_the_default_question(pg_pool):
    pid, _, _ = _publish({**PLAN, "has_plot_choice": True, "plot_choice_hint": "接下来会发生什么？"}, ENGLISH)
    assert [choice.question for choice in InteractService().list_plot_choices(pid)] == ["What happens next?"]


def test_english_chapter_is_left_as_it_is():
    result = {
        "chapter_seq": 1, "n7_prose": SIGN, "n3_character_audit": {"character_states": {"Zoë": {"mood": "wary"}}},
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup", key_beats=[SIGN], **CHOICE),
        "chapter_summary": ChapterSummary(chapter_id="CH_001", title="Fog", summary_200=SIGN),
    }
    assert in_english(result) is result


# ── lies stay hidden ──────────────────────────────────────────────────

def test_language_fix_does_not_tell_the_writer_the_truth_behind_a_lie(pg_pool):
    orch, pid = _book([lie()])
    orch.llm = llm = RecordingLLM([N4, *draft(CHINESE), ENGLISH, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    writer = [prompt for prompt in llm.prompts if "You are Agent 7" in prompt]
    assert len(writer) == 2 and not any(TRUTH in prompt for prompt in writer)
    assert any(TRUTH in prompt for prompt in llm.prompts)
