"""Gestures that every chapter repeats are found by counting and shown to the writer."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.prompts import get_prompt
from ai_novel.memory.repeated_phrases import (
    MAX_LINES,
    MAX_NEGATED_ACTIONS,
    MAX_PET_WORDS,
    MAX_PHRASES,
    negated_actions,
    pet_words,
    repeated_lines,
    repeated_phrases,
    worn_phrases,
)
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM
from tests.test_english_prompt_pipeline import _task, _tasks
from tests.test_lies_in_chapters import _book

DOOR = "She stopped with one hand on the frame."
KEY = "I touched the key in my pocket."


# ── which phrases count ───────────────────────────────────────────────

def test_gesture_shared_by_chapters_is_worn():
    chapters = [f"# Chapter 1: A\n\nRain fell. {DOOR}", f"# Chapter 2: B\n\nAt noon, {DOOR.lower()} Then she left."]
    assert worn_phrases(chapters) == ["she stopped with one hand on the frame"]


def test_gesture_repeated_inside_one_chapter_is_worn():
    assert worn_phrases([f"{KEY} It rained. {KEY}"]) == []
    assert worn_phrases([f"{KEY} It rained. {KEY} It stopped. {KEY}"]) == ["i touched the key in my pocket"]


def test_draft_is_compared_with_every_recent_chapter():
    chapters = [f"{DOOR} The lamp buzzed over the long counter.", KEY]
    assert repeated_phrases(f"{KEY} {DOOR} The lamp was cold.", chapters) == [
        "she stopped with one hand on the frame", "i touched the key in my pocket"]
    assert repeated_phrases("Nothing here was used before.", chapters) == []


@pytest.mark.parametrize(
    "text",
    [
        '"I touched the key in my pocket," he said.', "“I touched the key in my pocket,” he said.",
        '"It was late.\n\n"I touched the key in my pocket and\n\nleft."',
        "We crossed to the Alderford Free Library.", "It was stamped OCT 8 2025 by 9:40 that day.",
        "# Chapter 3: I touched the key in my pocket", "It was not the one that he had.", "The bell rang.", "",
    ],
    ids=["speech", "curly speech", "long speech", "names", "dates", "title", "function words", "short", "empty"],
)
def test_speech_names_dates_and_small_words_do_not_count(text):
    assert worn_phrases([text, text]) == [] and repeated_phrases(text, [text]) == []


def test_apostrophes_and_capitals_do_not_hide_a_repeat():
    assert repeated_phrases("I wiped the captain’s brass lamp.", ["Then i wiped the captain's brass lamp."]) == ["i wiped the captain's brass lamp"]


def test_shorter_piece_is_listed_only_when_it_is_used_more_often():
    chapters = ["I touched the key in my pocket again.", "I touched the key in my pocket again."]
    assert worn_phrases(chapters) == ["i touched the key in my pocket again"]
    chapters.append("He asked about the key in my pocket.")
    assert worn_phrases(chapters) == ["the key in my pocket", "i touched the key in my pocket again"]


def test_most_widespread_phrases_come_first_and_the_list_is_short():
    letters = [a + b for a in "abcdef" for b in "ghijkl"]
    text = " ".join(f"Cold {w}one met {w}two near {w}three." for w in letters)
    assert len(letters) > MAX_PHRASES
    phrases = worn_phrases([text, f"{text} {DOOR}", DOOR, DOOR])
    assert len(phrases) == MAX_PHRASES and phrases[0] == "she stopped with one hand on the frame"


@pytest.mark.parametrize(("words", "listed"), [(3, 0), (4, 1), (12, 1), (13, 0), (40, 0)])
def test_only_phrases_of_four_to_twelve_words_are_listed(words, listed):
    run = " ".join(f"word{chr(97 + n % 26)}{chr(97 + n // 26)}" for n in range(words))
    assert worn_phrases([f"Then. {run}.", f"Later. {run}."]) == [run] * listed


def test_letter_read_twice_does_not_crowd_out_a_gesture():
    letter = "*my dear june keep the ledger where the tide cannot reach it and tell nobody at the hall that you have seen what I wrote on the last page*"
    assert worn_phrases([f"{letter}\n\n{DOOR}", f"{letter}\n\n{DOOR}"]) == ["she stopped with one hand on the frame"]


def test_gesture_inside_a_letter_still_counts_when_used_elsewhere():
    letter = "I will wait by the cold brass lamp until the last boat has gone and nobody is left on the pier"
    assert worn_phrases([letter, letter, "She sat by the cold brass lamp."]) == ["by the cold brass lamp"]


def test_order_is_by_number_of_chapters_and_then_by_number_of_uses():
    lamp, piano = "I lit the brass lamp.", "He sat at the piano."
    chapters = [f"{DOOR} {lamp} {lamp} {lamp}", f"{DOOR} {lamp} {lamp}", DOOR, piano, piano]
    assert worn_phrases(chapters) == ["she stopped with one hand on the frame", "i lit the brass lamp", "he sat at the piano"]
    assert repeated_phrases(f"{piano} {lamp}", [f"{lamp} {lamp}", piano]) == ["i lit the brass lamp", "he sat at the piano"]


def test_first_chapter_has_nothing_to_compare_with():
    assert worn_phrases([]) == [] and repeated_phrases(f"{DOOR} {KEY}", []) == []


# ── what people say ───────────────────────────────────────────────────

@pytest.mark.parametrize(
    "draft, expected",
    [
        ('"The next box. Forty cards. The spring batch, actually."', ["the spring batch actually"]),
        ("“Well, the spring batch — actually!” she said.", ["the spring batch actually"]),
        ('"These are the cards, thirty, forty: the spring batch, actually, if you like."', ["these are the cards thirty forty the spring batch actually"]),
        ("These are the cards, she thought. The spring batch, actually.", []),
        ('"The spring batch," she said. "Actually."', []),
        ('"Spring batch, actually."', []),
        ('"That is what it was for."', []),
        ("", []),
    ],
    ids=["other words around it", "other marks", "longest run", "narration", "split between speeches", "short", "function words", "empty"],
)
def test_a_line_that_someone_says_again_is_found(draft, expected):
    earlier = '# Chapter 1: T\n\n"These are the cards. Thirty, forty — the spring batch, actually." It rained. "That is what it was for."'
    assert repeated_lines(draft, ["Nothing.", earlier]) == expected


def test_repeated_lines_are_few_and_the_longest_come_first():
    lines = [f'"Bring lamp{n} the brass key{" now please" * (n % 3)}."' for n in range(MAX_LINES + 5)]
    found = repeated_lines(" ".join(lines), ["\n\n".join(lines)])
    assert len(found) == MAX_LINES and [len(line) for line in map(str.split, found)] == sorted((len(line.split()) for line in found), reverse=True)
    assert repeated_lines(lines[0], []) == []


# ── who is told ───────────────────────────────────────────────────────

def _chapter(orch, pid: str, seq: int, body: str, *extra: str) -> RecordingLLM:
    prose = f"# Chapter {seq}: T\n\n{body}"
    orch.llm = llm = RecordingLLM([N4, N5, N3, N6, prose, *(extra or (N8_PASS,)), N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    return llm


def _plan(prompt: str) -> dict:
    return json.loads(prompt.split("<plan>\n")[1].split("\n</plan>")[0])


def test_writer_is_told_what_the_last_three_chapters_wore_out(pg_pool):
    orch, pid = _book([])
    bodies = [f"{DOOR} He sat down at the piano.", f"{DOOR} Rain fell.", f"{KEY} Rain fell.", "He sat down at the piano.", "It was over."]
    told = []
    for seq, body in enumerate(bodies, start=1):
        llm = _chapter(orch, pid, seq, body)
        novelist, dialogue = (_tasks(llm, agent)[0].get("worn_phrases") for agent in ("Agent 7", "Agent 6"))
        assert novelist == dialogue
        told.append(novelist)
    door = "she stopped with one hand on the frame"
    # By chapter 5 the first chapter is out of sight, so neither of its phrases is worn any more.
    assert told == [None, None, [door], [door], None]


def test_small_revisions_are_not_steered(pg_pool):
    orch, pid = _book([])
    for seq in (1, 2):
        _chapter(orch, pid, seq, DOOR)
    for scope, expected in (("prose", None), ("plan", ["she stopped with one hand on the frame"])):
        revise = json.dumps({**json.loads(N8_PASS), "verdict": "Revise", "revision_notes": "n", "revision_scope": scope})
        again = ["# Chapter 3: T\n\nx"] if scope == "prose" else [N5, N3, N6, "# Chapter 3: T\n\nx"]
        orch.llm = llm = RecordingLLM([N4, N5, N3, N6, "# Chapter 3: T\n\nRain.", revise, *again, N8_PASS, N9_PASS, N10])
        orch.run_chapter_for_project(pid, 3)
        first, second = _tasks(llm, "Agent 7")
        assert first["worn_phrases"] == ["she stopped with one hand on the frame"]
        assert second.get("worn_phrases") == expected


@pytest.mark.self_check
def test_self_check_sees_and_can_change_a_repeated_gesture(pg_pool):
    orch, pid = _book([])
    nothing = json.dumps({"edits": []})
    first = _chapter(orch, pid, 1, f"{DOOR}\n\nRain.\n\nFog.\n\nDark.", nothing, N8_PASS)
    swap = json.dumps({"habit_edits": [{"find": "She stopped with one hand on the frame.", "replace": "She turned back for her hat."}]})
    second = _chapter(orch, pid, 2, f"{DOOR}\n\nSnow.\n\nIce.\n\nDusk.", swap, N8_PASS)
    plans = [_plan(next(p for p in llm.prompts if p.startswith(get_prompt("self-check")))) for llm in (first, second)]
    assert [plan.get("repeated_phrases") for plan in plans] == [None, ["she stopped with one hand on the frame"]]
    assert "She turned back for her hat." in orch._chapters.get(pid, 2).content


@pytest.mark.self_check
def test_self_check_sees_and_can_change_a_line_said_before(pg_pool):
    orch, pid = _book([])
    line = '"It is the spring batch, actually," said Ada.'
    first = _chapter(orch, pid, 1, f"{line}\n\nRain.\n\nFog.\n\nDark.", json.dumps({"edits": []}), N8_PASS)
    swap = json.dumps({"habit_edits": [{"find": "It is the spring batch, actually,", "replace": "More of the same, I'm afraid,"}]})
    second = _chapter(orch, pid, 2, f"{line}\n\nSnow.\n\nIce.\n\nDusk.", swap, N8_PASS)
    plans = [_plan(next(p for p in llm.prompts if p.startswith(get_prompt("self-check")))) for llm in (first, second)]
    assert [plan.get("repeated_lines") for plan in plans] == [None, ["it is the spring batch actually"]]
    assert all("repeated_phrases" not in plan for plan in plans)
    assert "More of the same, I'm afraid," in orch._chapters.get(pid, 2).content


def test_speech_habits_are_kept_without_lines_to_copy():
    # A sample line saved in a profile came back word for word two chapters later.
    assert "without a sample line, a quotation, or a gesture" in get_prompt("character-psychologist")
    assert "that line has been said already" in get_prompt("dialog-specialist")


def test_prompts_explain_the_lists():
    assert "`repeated_lines`" in get_prompt("self-check")
    assert all("`worn_phrases`" in get_prompt(agent) for agent in ("editor", "dialog-specialist"))
    assert "`repeated_phrases`" in get_prompt("self-check") and '"habit_edits"' in get_prompt("self-check")
    assert "`negated_actions`" in get_prompt("self-check") and "at most ten" in get_prompt("self-check")
    assert "A turn of phrase that readers would remember" in get_prompt("self-check")
    assert "what they do not do" in get_prompt("editor")
    assert "how the last two chapters ended" in get_prompt("narrative-designer")
    assert "Compare the opening and the ending with those of the last two chapters" in get_prompt("beta-reader")
    assert "`pet_words`" in get_prompt("self-check") and "its full description once" in get_prompt("self-check")
    assert "states a time, number, or fact" in get_prompt("self-check")
    assert "plain names for places and objects" in get_prompt("self-check")
    assert "A pet word or a form of address marks a voice" in get_prompt("dialog-specialist")
    assert "at most twice in a chapter" in get_prompt("dialog-specialist")
    assert "Describe an object fully once" in get_prompt("editor")
    assert "plain names for places and objects" in get_prompt("editor")


# ── negated gestures ──────────────────────────────────────────────────

def test_negated_actions_finds_common_forms_only_above_threshold():
    three = (
        "He did not answer.\n\n"
        "She said nothing.\n\n"
        "His hands had not moved."
    )
    assert negated_actions(three) == []

    four = (
        f"{three}\n\n"
        "He made no move toward the door."
    )
    assert negated_actions(four) == [
        "He did not answer.",
        "She said nothing.",
        "His hands had not moved.",
        "He made no move toward the door.",
    ]

    variants = (
        "He didn't blink. "
        "She didn’t look up. "
        "He hadn't turned around. "
        "She answered nothing. "
        "He replied nothing. "
        "I did not know why, and he did not answer. "
        "She made no reply."
    )
    found = negated_actions(variants)
    assert found == [
        "He didn't blink.",
        "She didn’t look up.",
        "He hadn't turned around.",
        "She answered nothing.",
        "He replied nothing.",
        "I did not know why, and he did not answer.",
        "She made no reply.",
    ]


def test_negated_actions_skips_dialogue_headings_and_mental_states():
    text = "\n\n".join([
        "# Chapter 1: He did not answer.",
        '"He did not answer. She said nothing."',
        "“His hands had not moved. He made no move.”",
        "I did not know where she went.",
        "I did not want to stay.",
        "I didn't think he saw me.",
        "She did not have the key.",
        "He had not been there since spring.",
        "It did not matter.",
        "It made no sense.",
    ])
    assert negated_actions(text) == []


def test_negated_actions_caps_list_at_max():
    text = " ".join(f"Person{n} did not answer." for n in range(MAX_NEGATED_ACTIONS + 5))
    found = negated_actions(text)
    assert len(found) == MAX_NEGATED_ACTIONS
    assert found[0] == "Person0 did not answer."
    assert found[-1] == f"Person{MAX_NEGATED_ACTIONS - 1} did not answer."


@pytest.mark.self_check
def test_self_check_receives_negated_actions_only_above_threshold(pg_pool):
    orch, pid = _book([])
    nothing = json.dumps({"edits": []})
    few = _chapter(orch, pid, 1, "He did not answer. She said nothing. His hands had not moved.", nothing, N8_PASS)
    many = _chapter(
        orch,
        pid,
        2,
        "He did not answer. She said nothing. His hands had not moved. He made no move.",
        nothing,
        N8_PASS,
    )
    plans = [_plan(next(p for p in llm.prompts if p.startswith(get_prompt("self-check")))) for llm in (few, many)]
    assert "negated_actions" not in plans[0]
    assert plans[1]["negated_actions"] == [
        "He did not answer.",
        "She said nothing.",
        "His hands had not moved.",
        "He made no move.",
    ]


# ── pet words in dialogue ─────────────────────────────────────────────

def test_pet_words_finds_repeated_addresses_and_fillers():
    draft = "\n\n".join([
        '"Come along, dear." "Stay right there, dear." "I told you, dear." "No harm done, dear." "Wait here, dear."',
        '"Now then, let us start." "Now then, take a seat." "Now then, check the list." "Now then, look closer."',
        '"Look," she said, "we have to go." "Look, I tried to call." "Look, it is getting late."',
        '"Mind you, keep it quiet." "Mind you, lock the door."',  # only twice: excluded
    ])
    assert pet_words(draft) == ["dear (5)", "now then (4)", "look (3)"]


def test_pet_words_ignores_names_replies_short_utterances_and_narration():
    draft = "\n\n".join([
        "# Chapter 1: Come along, dear.",
        "I spoke with Nora in the hall. Now then, the rain stopped. Yes, yes, yes.",
        '"Nora, please open that door." "Nora, please hand me the box." "Nora, please close the window."',
        '"Come here, Dale." "Look over there, Dale." "Wait by the door, Dale."',
        '"Yes, I saw the note." "Yes, I told him." "Yes, we left early."',
        '"No, that is wrong." "No, he stayed home." "No, leave it alone."',
        '"All right, I will go." "All right, tell me later." "All right, close the book."',
        '"Okay, we can start." "Okay, stay right there." "Okay, hand it over."',
        '"Thanks, I owe you one." "Thanks, you saved me." "Thanks, see you soon."',
        '"Sorry, I forgot that." "Sorry, I was late." "Sorry, it slipped past."',
        '"Wait." "Wait." "Wait." "Come in." "Come in." "Come in."',
        '"Wait," she said. "Wait," he said. "Wait," I said.',
    ])
    assert pet_words(draft) == []
    assert pet_words("") == []


def test_pet_words_sorts_by_count_then_name_and_caps_at_five():
    draft = " ".join([
        *(['"Honey, listen to me."'] * 4),
        *(['"Listen, I mean it."'] * 3),
        *(['"Darling, stay put."'] * 3),
        *(['"Well, let us go."'] * 3),
        *(['"Friend, hear me out."'] * 3),
        *(['"Pal, take a breath."'] * 5),
        *(['"Buddy, step back."'] * 3),
    ])
    found = pet_words(draft)
    assert len(found) == MAX_PET_WORDS
    assert found == ["pal (5)", "honey (4)", "buddy (3)", "darling (3)", "friend (3)"]


@pytest.mark.self_check
def test_pet_words_only_reach_self_check(pg_pool):
    orch, pid = _book([])
    nothing = json.dumps({"edits": []})
    quiet = _chapter(orch, pid, 1, '"Come along, dear." "Stay right there, dear."', nothing, N8_PASS)
    loud = _chapter(
        orch,
        pid,
        2,
        '"Come along, dear." "Stay right there, dear." "I told you, dear." "Now then, let us start."',
        nothing,
        N8_PASS,
    )
    quiet_plan = _plan(next(p for p in quiet.prompts if p.startswith(get_prompt("self-check"))))
    loud_plan = _plan(next(p for p in loud.prompts if p.startswith(get_prompt("self-check"))))
    assert "pet_words" not in quiet_plan
    assert loud_plan["pet_words"] == ["dear (3)"]
    for prompt in loud.prompts:
        if not prompt.startswith(get_prompt("self-check")):
            assert "pet_words" not in _task(prompt)


# ── where the text comes from ─────────────────────────────────────────

def test_published_before_returns_only_earlier_published_chapters_of_this_book(pg_pool):
    from tests.test_chapter_retry import INIT

    orch, pid = _book([])
    other_orch = type(orch)(RecordingLLM(list(INIT)))
    other_pid, _ = other_orch.init_project_with_proposal("other novel", project_name="other_book")
    other_orch.confirm_project(other_pid, preferred_time_window=None, max_chapters_per_day=9)
    _chapter(other_orch, other_pid, 1, "Body other.")
    for seq in (1, 2, 3, 4):
        _chapter(orch, pid, seq, f"Body {seq}.")
    with pg_pool.transaction() as conn:
        conn.execute("UPDATE chapters SET status = 'draft' WHERE project_id = %s AND seq = 2", (pid,))

    def earlier(before: int) -> list[tuple[int, str]]:
        return [(seq, text.split("Body ")[1]) for seq, text in orch._chapters.published_before(pid, before_seq=before)]

    assert earlier(5) == [(1, "1."), (3, "3."), (4, "4.")]
    assert earlier(4) == [(1, "1."), (3, "3.")]
    assert earlier(1) == []
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            orch._chapters.published_before(pid, before_seq=bad)
