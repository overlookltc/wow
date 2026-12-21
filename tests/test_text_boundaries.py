"""Where the chapter ends and its record begins, and where a correction may land."""
from __future__ import annotations

import pytest

from ai_novel.agents.self_check import apply_edits, apply_record_edits
from ai_novel.agents.summary_parser import split_record

RECORD = '{"title": "Fog", "key_events": [], "summary_200": "Nora lands."}'


@pytest.mark.parametrize(
    "text",
    [
        f"She left.\n\n[SUMMARY_JSON]\n{RECORD}",
        f"She left.\n\n**[SUMMARY_JSON]**\n```json\n{RECORD}\n```",
        f"She left.\n\n### Part 2: The Record\n[SUMMARY_JSON]\n{RECORD}",
        f"Part 1: The Chapter\n\nShe left.\n\n---\n\n**Part 2: the record**\n\n[SUMMARY_JSON]\n{RECORD}",
        f"She left.\n\n`[SUMMARY_JSON]`\n{RECORD}",
        f"She left.\n\n**Part 2**\n\n[SUMMARY_JSON]\n{RECORD}",
        f"She left.\n\n**Part 2 \u2014 The Record**\n{RECORD}",
        f"She left.\n\nSUMMARY_JSON\n{RECORD}",
        f"She left.\n\n[SUMMARY JSON]:\n```json\n{RECORD}\n```",
        f"She left.\n\n{RECORD}",
        f"She left.\n\n```json\n{RECORD}\n```",
    ],
    ids=["plain", "bold", "part_label", "both_labels", "code", "bare_part", "dash_part", "bare_marker", "spaced_marker", "no_marker", "no_marker_fenced"],
)
def test_reader_never_sees_the_record_or_its_labels(text):
    from ai_novel.utils import extract_json
    prose, record = split_record(text)
    assert prose == "She left."
    assert extract_json(record)["title"] == "Fog"


@pytest.mark.parametrize(
    "text",
    [
        "# Fog\n\nShe left.",
        "Part of her knew.\n\nShe left. Part 2 of the plan could wait.",
        'The screen read {"error": 5}. She left.',
        "She left.\n\n*\n\nHe stayed.",
        "# Part 1\n\nShe left.\n\nPart 2 of the plan could wait.",
    ],
)
def test_ordinary_text_is_left_alone(text):
    assert split_record(text) == (text, "")


def _edit(find: str, replace: str) -> dict[str, str]:
    return {"find": find, "replace": replace, "problem": "p"}


def test_correction_cannot_land_inside_a_word():
    prose = "The cart rolled past the art room."
    assert apply_edits("The cart rolled on.", [_edit("art", "craft")])[0] == "The cart rolled on."
    assert apply_edits(prose, [_edit("art room", "craft room")])[0] == "The cart rolled past the craft room."


def test_correction_that_was_ambiguous_in_the_draft_stays_refused():
    prose = "Dale took the blue cup. Ruth took the blue cup."
    edits = [_edit("Dale took the blue cup", "Dale took the red mug"), _edit("the blue cup", "the green cup")]
    fixed, refused = apply_edits(prose, edits)
    assert fixed == "Dale took the red mug. Ruth took the blue cup." and len(refused) == 1


def test_correction_may_fix_text_that_an_earlier_one_wrote():
    fixed, refused = apply_edits("She had two cups.", [_edit("two cups", "three cups"), _edit("three cups", "four cups")])
    assert (fixed, refused) == ("She had four cups.", [])


def test_record_corrections_follow_the_same_rules():
    record = {"summary_200": "The cart is gone.", "key_events": [{"outcome": "Dale has it. Ruth has it."}]}
    fixed, refused = apply_record_edits(record, [_edit("art", "x"), _edit("Dale has it", "Dale lost the key"), _edit("has it", "y")])
    assert fixed["summary_200"] == "The cart is gone."
    assert fixed["key_events"][0]["outcome"] == "Dale lost the key. Ruth has it."
    assert len(refused) == 2
