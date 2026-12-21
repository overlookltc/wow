"""Rules of the lie ledger: which lies are fair, when each step is due, and who may know the truth."""
from __future__ import annotations

import json
import logging

import pytest

from ai_novel.agents.self_check import apply_record_edits
from ai_novel.agents.summary_parser import coerce_chapter_summary
from ai_novel.memory.lie_ledger import lies_for_planners, lies_for_writers, plan_lies, record_chapter

VOLUMES = [{"volume": 1, "chapters": 6}, {"volume": 2, "chapters": 6}]


def lie(**changes) -> dict:
    return {
        "speaker": "Owen", "claim": "I took the 5:40 boat.", "truth": "He took the mail run at 7:10.",
        "motive": "He met someone.", "tell_chapter": 1, "clues": [{"chapter": 2, "detail": "A 7:10 ticket stub."}],
        "expose_chapter": 3, "reader_first": False, "misreading": "", **changes,
    }


def _later(start: int, **changes) -> dict:
    """The same lie, moved ``start`` chapters later."""
    return lie(tell_chapter=start + 1, clues=[{"chapter": start + 2, "detail": "A 7:10 ticket stub."}], expose_chapter=start + 3, **changes)


def names(ledger: list, seq: int) -> dict[str, list[str]]:
    return {group: [item.get("item_id", item["claim"]) for item in items]
            for group, items in lies_for_planners(ledger, seq).items()}


# ── planning ──────────────────────────────────────────────────────────

def test_fair_lie_is_planned_with_an_id():
    [planned] = plan_lies([lie()], VOLUMES)
    assert planned["lie_id"] == "LIE_001" and planned["told_in"] is None and planned["exposed_in"] is None
    assert planned["clues"] == [{"chapter": 2, "detail": "A 7:10 ticket stub.", "shown_in": None}]


@pytest.mark.parametrize(
    "bad",
    [
        lie(speaker=""), lie(claim=None), lie(truth="<what really happened>"), lie(claim=["x"]),
        lie(truth="I TOOK the 5:40 boat."),
        lie(expose_chapter=1), lie(tell_chapter=4), lie(tell_chapter=True), lie(tell_chapter=float("nan")),
        lie(expose_chapter=float("inf")), lie(tell_chapter=0), lie(expose_chapter=2.5), lie(expose_chapter=13),
        lie(clues=[]), lie(clues="stub"), lie(clues=[None, {"chapter": 2}, {"chapter": 2, "detail": " "}]),
        lie(clues=[{"chapter": 3, "detail": "Seen too late."}]), lie(clues=[{"chapter": 1, "detail": "Seen as he says it."}]),
        "Owen lies", None,
    ],
)
def test_unfair_or_malformed_lies_are_dropped_and_the_rest_kept(bad, caplog):
    with caplog.at_level(logging.WARNING):
        planned = plan_lies([bad, lie(speaker="Mavis")], VOLUMES)
    assert [p["speaker"] for p in planned] == ["Mavis"] and planned[0]["lie_id"] == "LIE_001"
    assert "planned lie 1 dropped" in caplog.text


def test_loose_chapter_numbers_are_understood():
    [planned] = plan_lies([lie(tell_chapter="chapter 1", expose_chapter=3.0, clues=[{"chapter": "2", "detail": "d"}])], None)
    assert (planned["tell_chapter"], planned["clues"][0]["chapter"], planned["expose_chapter"]) == (1, 2, 3)


@pytest.mark.parametrize("raw", [None, "none", {}, 3, []])
def test_books_without_lies_have_an_empty_ledger(raw):
    assert plan_lies(raw, VOLUMES) == [] and lies_for_planners([], 1) == {}


def test_a_chapter_takes_at_most_two_new_lies():
    planned = plan_lies([lie(speaker=s) for s in ("A", "B", "C")] + [_later(1, speaker="D")], VOLUMES)
    assert [p["speaker"] for p in planned] == ["A", "B", "D"]


@pytest.mark.parametrize(("count", "flagged"), [(3, 0), (4, 1), (8, 2)])
def test_reader_is_ahead_in_at_most_one_lie_out_of_four(count, flagged):
    lies = [_later(n, reader_first="true", misreading="An old ticket.") for n in range(count)]
    planned = plan_lies(lies, VOLUMES)
    assert [p["reader_first"] for p in planned] == [True] * flagged + [False] * (count - flagged)
    assert all(bool(p["misreading"]) == p["reader_first"] for p in planned)


def test_reader_is_not_ahead_without_a_reason_for_the_sleuth_to_miss_it():
    planned = plan_lies([_later(n, reader_first=True) for n in range(4)], VOLUMES)
    assert not any(p["reader_first"] for p in planned)


# ── one chapter at a time ─────────────────────────────────────────────

def test_lie_is_told_then_hinted_then_exposed():
    ledger = plan_lies([lie()], VOLUMES)
    assert names(ledger, 1) == {"tell": ["LIE_001:tell"]}
    ledger = record_chapter(ledger, 1, {"LIE_001:tell": "on_page"})
    assert names(ledger, 2) == {"clue": ["LIE_001:clue1"], "standing": ["I took the 5:40 boat."]}
    ledger = record_chapter(ledger, 2, {"LIE_001:clue1": "on_page"})
    assert names(ledger, 3) == {"expose": ["LIE_001:expose"]}
    assert lies_for_planners(ledger, 3)["expose"][0]["clues_seen"] == ["A 7:10 ticket stub."]
    ledger = record_chapter(ledger, 3, {"LIE_001:expose": "on_page"})
    assert names(ledger, 4) == {}
    assert (ledger[0]["told_in"], ledger[0]["clues"][0]["shown_in"], ledger[0]["exposed_in"]) == (1, 2, 3)


def test_lie_nobody_has_heard_cannot_be_exposed():
    ledger = record_chapter(plan_lies([lie()], VOLUMES), 1, {"LIE_001:tell": "missing"})
    ledger = record_chapter(ledger, 2, {"LIE_001:tell": False})
    assert names(ledger, 3) == {"tell": ["LIE_001:tell"]}
    assert lies_for_planners(ledger, 3)["tell"][0]["late"] is True


def test_clue_waits_until_the_lie_has_been_told():
    ledger = record_chapter(plan_lies([lie()], VOLUMES), 1, {"LIE_001:tell": "missing"})
    assert names(ledger, 2) == {"tell": ["LIE_001:tell"]}
    assert names(record_chapter(ledger, 2), 3) == {"clue": ["LIE_001:clue1"], "standing": ["I took the 5:40 boat."]}


def test_lie_without_an_earlier_clue_cannot_be_exposed():
    ledger = record_chapter(plan_lies([lie()], VOLUMES), 1)
    ledger = record_chapter(ledger, 2, {"LIE_001:clue1": "missing"})
    due = names(ledger, 3)
    assert due == {"clue": ["LIE_001:clue1"], "standing": ["I took the 5:40 boat."]}
    assert names(record_chapter(ledger, 3), 4) == {"expose": ["LIE_001:expose"]}


def test_missed_exposure_stays_due():
    ledger = plan_lies([lie()], VOLUMES)
    for seq, checks in ((1, None), (2, None), (3, {"LIE_001:expose": " Missing "})):
        ledger = record_chapter(ledger, seq, checks)
    [item] = lies_for_planners(ledger, 4)["expose"]
    assert item["late"] is True


def test_postponed_lies_still_come_two_at_a_time():
    lies = [lie(speaker=s, tell_chapter=t, expose_chapter=5) for s, t in (("A", 1), ("B", 1), ("C", 2))]
    for item in lies:
        item["clues"] = [{"chapter": 4, "detail": "d"}]
    ledger = plan_lies(lies, VOLUMES)
    ledger = record_chapter(ledger, 1, {"LIE_001:tell": "missing", "LIE_002:tell": "missing"})
    assert names(ledger, 2)["tell"] == ["LIE_001:tell", "LIE_002:tell"]
    ledger = record_chapter(ledger, 2)
    assert [entry["told_in"] for entry in ledger] == [2, 2, None]


@pytest.mark.parametrize("checks", [None, "ok", [], {"LIE_009:tell": "missing"}])
def test_a_passed_chapter_counts_unless_the_reviewer_says_otherwise(checks):
    assert record_chapter(plan_lies([lie()], VOLUMES), 1, checks)[0]["told_in"] == 1


def test_damaged_entries_are_skipped_but_not_deleted():
    good = plan_lies([lie()], VOLUMES)[0]
    ledger = [{"speaker": "?"}, good, "text"]
    assert names(ledger, 1) == {"tell": ["LIE_001:tell"]}
    updated = record_chapter(ledger, 1)
    assert updated[0] == {"speaker": "?"} and updated[1]["told_in"] == 1 and updated[2] == "text"
    assert lies_for_planners("broken", 1) == {} and record_chapter(None, 1) == []


# ── who may know the truth ────────────────────────────────────────────

def test_writers_learn_the_truth_only_when_it_comes_out():
    ledger = plan_lies([_later(n, reader_first=True, misreading="An old ticket.") for n in range(4)], VOLUMES)
    for seq in range(1, 7):
        planned = lies_for_planners(ledger, seq)
        written = lies_for_writers(planned)
        assert set(written) == set(planned)
        hidden = {name: items for name, items in written.items() if name != "expose"}
        assert "mail run" not in json.dumps(hidden) and "met someone" not in json.dumps(hidden)
        assert "mail run" in json.dumps(planned)
        assert all("truth" in item for item in written.get("expose", []))
        ledger = record_chapter(ledger, seq)


def test_writer_is_not_told_which_lie_a_clue_breaks():
    ledger = record_chapter(plan_lies([lie()], VOLUMES), 1)
    assert lies_for_writers(lies_for_planners(ledger, 2))["clue"] == [{"detail": "A 7:10 ticket stub."}]


# ── claims in the chapter record ──────────────────────────────────────

def test_claims_are_kept_apart_from_facts():
    summary, dropped = coerce_chapter_summary({"claims": [
        {"speaker": "Owen", "claim": "I took the 5:40 boat."}, {"character": "Mavis", "statement": "June left early."},
        "The inn is haunted.", {"speaker": "Owen"}, {"speaker": "<character>", "claim": "<what they said>"}, None,
    ]}, "CH_001")
    assert [(c.speaker, c.claim) for c in summary.claims] == [
        ("Owen", "I took the 5:40 boat."), ("Mavis", "June left early."), ("", "The inn is haunted.")]
    assert len(dropped) == 3
    assert coerce_chapter_summary({}, "CH_001")[0].claims == []


RECORD = {
    "chapter_id": "CH_001", "summary_200": "At 6:50 Willa finds the mug.",
    "key_events": [{"event_type": "x", "trigger_seed": "SED_001", "outcome": "The mug moves to the desk."}],
    "unresolved_threads": ["Who moved the mug?"], "claims": [],
}


def test_record_edit_changes_one_place():
    edits = [{"find": "6:50", "replace": "6:30"}, {"find": "to the desk", "replace": "to the shelf"}]
    record, refused = apply_record_edits(RECORD, edits)
    assert refused == [] and record["summary_200"] == "At 6:30 Willa finds the mug."
    assert record["key_events"][0]["outcome"] == "The mug moves to the shelf."
    assert RECORD["summary_200"].startswith("At 6:50")


@pytest.mark.parametrize(
    "edit",
    [{"find": "mug", "replace": "cup"}, {"find": "absent", "replace": "x"}, {"find": "SED_001", "replace": "SED_002"},
     {"find": "CH_001", "replace": "CH_009"}, {"find": "6:50", "replace": None}, {"find": "6:50", "replace": "w " * 200}, "6:50"],
)
def test_unclear_record_edits_are_refused(edit):
    record, refused = apply_record_edits(RECORD, [edit])
    assert record == RECORD and len(refused) == 1


@pytest.mark.parametrize("edits", [None, {}, "x"])
def test_no_record_edits_leave_the_record_alone(edits):
    assert apply_record_edits(RECORD, edits) == (RECORD, [])
