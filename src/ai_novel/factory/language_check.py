"""Find Chinese, Japanese, or Korean text in a chapter that must be in English."""
from __future__ import annotations

import re
from typing import Any

# After one revision, up to this many characters may stay: a shop sign or a name the story needs
# on the page must not suspend a book. More means that the chapter is not in English.
MAX_FOREIGN_CHARS = 10
_QUOTED_PASSAGES = 5
_CONTEXT = 20
# Letters and full-width punctuation. Accents, curly quotes, dashes, and arrows are not in here.
_FOREIGN = re.compile(
    "[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef"
    "\U00020000-\U0003ffff]"
)


def count_foreign(value: Any) -> int:
    """How many such characters the texts in ``value`` hold."""
    return sum(len(_FOREIGN.findall(text)) for text in _texts(value))


def foreign_passages(value: Any) -> list[str]:
    """The first few places with such text, each with a little of what surrounds it."""
    passages: list[str] = []
    for text in _texts(value):
        end = 0
        for match in _FOREIGN.finditer(text):
            if match.start() < end:
                continue
            if len(passages) == _QUOTED_PASSAGES:
                return passages
            end = match.end() + _CONTEXT
            passages.append(" ".join(text[max(0, match.start() - _CONTEXT):end].split()))
    return passages


def _texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts(item)]
    return []
