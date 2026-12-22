"""A chapter that is not all in English goes back to the writer, and a stray sign does not stop a book."""
from __future__ import annotations

import json

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.factory.language_check import MAX_FOREIGN_CHARS, count_foreign, foreign_passages
from ai_novel.memory.l1_buffer import L1Buffer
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


# ── lies stay hidden ──────────────────────────────────────────────────

def test_language_fix_does_not_tell_the_writer_the_truth_behind_a_lie(pg_pool):
    orch, pid = _book([lie()])
    orch.llm = llm = RecordingLLM([N4, *draft(CHINESE), ENGLISH, N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, 1))
    writer = [prompt for prompt in llm.prompts if "You are Agent 7" in prompt]
    assert len(writer) == 2 and not any(TRUTH in prompt for prompt in writer)
    assert any(TRUTH in prompt for prompt in llm.prompts)
