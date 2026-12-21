"""Apply the writer's own small corrections to a draft, and refuse anything larger."""
from __future__ import annotations

from typing import Any

# A correction touches a passage, not a page.
MAX_EDIT_WORDS = 120
# Closing paragraphs may be corrected but not padded: in trials every edit that lengthened
# an ending turned a sharp last line into an explanation.
CLOSING_PARAGRAPHS = 3
MAX_CLOSING_GROWTH = 2


def apply_edits(prose: str, edits: Any) -> tuple[str, list[str]]:
    """Return the corrected prose and the reasons for any edits that were refused.

    An edit must quote text that occurs exactly once, so it can never land in the wrong place.
    """
    refused: list[str] = []
    for edit in edits if isinstance(edits, list) else []:
        reason = _refusal(prose, edit)
        if reason:
            refused.append(reason)
        else:
            prose = prose.replace(edit["find"], edit["replace"])
    return prose, refused


def _refusal(prose: str, edit: Any) -> str | None:
    find = edit.get("find") if isinstance(edit, dict) else None
    replace = edit.get("replace") if isinstance(edit, dict) else None
    if not isinstance(find, str) or not isinstance(replace, str) or not find.strip():
        return "malformed edit"
    if prose.count(find) != 1:
        return "quoted text is missing or not unique"
    before, after = len(find.split()), len(replace.split())
    if max(before, after) > MAX_EDIT_WORDS:
        return "edit is too large"
    start = prose.index(find)
    if prose.startswith("#") and start < len(prose.split("\n", 1)[0]):
        return "the title line is fixed"
    if start + len(find) > _closing_start(prose) and after - before > MAX_CLOSING_GROWTH:
        return "edit lengthens the ending"
    return None


def _closing_start(prose: str) -> int:
    """Where the last few paragraphs begin."""
    position = len(prose.rstrip())
    for _ in range(CLOSING_PARAGRAPHS):
        position = prose.rfind("\n\n", 0, position)
        if position < 0:
            return 0
    return position
