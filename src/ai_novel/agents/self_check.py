"""Apply the writer's own small corrections to a draft, and refuse anything larger."""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable

# A correction touches a passage, not a page.
MAX_EDIT_WORDS = 120
# Closing paragraphs may be corrected but not padded: in trials every edit that lengthened
# an ending turned a sharp last line into an explanation.
CLOSING_PARAGRAPHS = 3
MAX_CLOSING_GROWTH = 2
# Replacing worn gestures is a matter of taste, so it stays rare.
MAX_HABIT_EDITS = 10
NOT_UNIQUE = "quoted text is missing or not unique"
MALFORMED = "malformed edit"
_WORD = re.compile(r"\w+(?:[:.'’-]\w+)*")
_EVERYDAY = frozenset(
    "a an the and or but of to in on at by for with from as is are was were be been it its he she his her "
    "him they them their i you we my your that this not had has have do did so if then".split()
)
_RECORD_IDS = {"chapter_id", "id", "trigger_seed", "old_status", "new_status"}


def correct_chapter(
    prose: str, record: dict[str, Any] | None, report: dict[str, Any]
) -> tuple[str, dict[str, Any] | None, list[str]]:
    """Apply the corrections to the text and to its record, and return why any were refused."""
    prose, done, failed = _apply(prose, report.get("edits"))
    refused = [reason for _, reason in failed]
    # A refused change of gesture says nothing about the facts, so it does not hold back the record.
    habits = report.get("habit_edits")
    prose, _, unchanged = _apply(prose, habits[:MAX_HABIT_EDITS] if isinstance(habits, list) else None)
    refused += [reason for _, reason in unchanged]
    if record:
        # Repeating a refused correction in the record would make it contradict the published text,
        # unless the text already says it.
        words = _words(prose)
        undone: set[str] = set()
        for edit, reason in failed:
            if reason != MALFORMED:
                removed, added = _changes(edit)
                if removed & words or added - words:
                    undone |= removed | added
        for edit in done:
            undone -= set().union(*_changes(edit))
        record, bad = apply_record_edits(record, report.get("record_edits"), undone)
        record["claims"] = [claim for claim in record.get("claims") or [] if claim["claim"].strip()]
        refused += bad
    return prose, record, refused


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _EVERYDAY


def _changes(edit: dict[str, str]) -> tuple[set[str], set[str]]:
    """The telling words that an edit removes and adds."""
    old, new = _words(edit["find"]), _words(edit["replace"])
    return old - new, new - old


def apply_edits(prose: str, edits: Any) -> tuple[str, list[str]]:
    """Return the corrected prose and the reasons for any edits that were refused.

    An edit must quote whole words that occur exactly once, and must not have been ambiguous
    before earlier edits, so it cannot land in the wrong place.
    """
    prose, _, failed = _apply(prose, edits)
    return prose, [reason for _, reason in failed]


def _apply(prose: str, edits: Any) -> tuple[str, list[Any], list[tuple[Any, str]]]:
    done: list[Any] = []
    failed: list[tuple[Any, str]] = []
    draft = prose
    for edit in edits if isinstance(edits, list) else []:
        reason = _refusal(prose, edit, draft)
        if reason:
            failed.append((edit, reason))
        else:
            prose = prose.replace(edit["find"], edit["replace"])
            done.append(edit)
    return prose, done, failed


def _matches(text: str, find: str) -> list[bool]:
    """One entry for each place ``find`` occurs: whether it starts and ends between words."""
    def inside_word(at: int) -> bool:
        return 0 < at < len(text) and text[at - 1].isalnum() and text[at].isalnum()

    found = []
    start = text.find(find)
    while start >= 0:
        found.append(not inside_word(start) and not inside_word(start + len(find)))
        start = text.find(find, start + 1)
    return found


def _refusal(prose: str, edit: Any, draft: str) -> str | None:
    problem = _bad_edit(edit)
    if not problem and (_matches(prose, edit["find"]) != [True] or len(_matches(draft, edit["find"])) > 1):
        problem = NOT_UNIQUE
    if problem:
        return problem
    find = edit["find"]
    start = prose.index(find)
    if prose.startswith("#") and start < len(prose.split("\n", 1)[0]):
        return "the title line is fixed"
    growth = len(edit["replace"].split()) - len(find.split())
    if start + len(find) > _closing_start(prose) and growth > MAX_CLOSING_GROWTH:
        return "edit lengthens the ending"
    return None


def _bad_edit(edit: Any) -> str | None:
    find = edit.get("find") if isinstance(edit, dict) else None
    replace = edit.get("replace") if isinstance(edit, dict) else None
    if not isinstance(find, str) or not isinstance(replace, str) or not find.strip():
        return MALFORMED
    if max(len(find.split()), len(replace.split())) > MAX_EDIT_WORDS:
        return "edit is too large"
    return None


def _closing_start(prose: str) -> int:
    """Where the last few paragraphs begin."""
    position = len(prose.rstrip())
    for _ in range(CLOSING_PARAGRAPHS):
        position = prose.rfind("\n\n", 0, position)
        if position < 0:
            return 0
    return position


def apply_record_edits(
    record: dict[str, Any], edits: Any, undone: Iterable[str] = ()
) -> tuple[dict[str, Any], list[str]]:
    """Correct the chapter record the same way: each edit must match one place in its text.

    ``undone`` holds words from text corrections that were refused; edits that change them are too.
    """
    refused: list[str] = []
    original = record
    for edit in edits if isinstance(edits, list) else []:
        problem = _bad_edit(edit)
        if not problem and set().union(*_changes(edit)) & set(undone):
            problem = "the text keeps the old wording"
        if not problem:
            before: list[bool] = []
            hits: list[bool] = []
            _map_text(original, lambda text: _swap(text, edit, before))
            changed = _map_text(record, lambda text: _swap(text, edit, hits))
            problem = None if hits == [True] and len(before) <= 1 else NOT_UNIQUE
        if problem:
            refused.append(f"record: {problem}")
        else:
            record = changed
    return record, refused


def _swap(text: str, edit: dict[str, str], hits: list[bool]) -> str:
    hits.extend(_matches(text, edit["find"]))
    return text.replace(edit["find"], edit["replace"])


def _map_text(value: Any, change: Callable[[str], str]) -> Any:
    """Apply ``change`` to every text value, leaving ids and statuses alone."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [_map_text(item, change) for item in value]
    if isinstance(value, dict):
        return {key: item if key in _RECORD_IDS else _map_text(item, change) for key, item in value.items()}
    return value
