"""Phrases that recur word for word across recent chapters.

Each chapter is written without sight of the earlier ones, so a gesture that suits a character
comes back again and again. Counting the words shows it without asking the model.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterator, Sequence

RECENT_CHAPTERS = 3
MAX_PHRASES = 30
# A longer run that comes back word for word is a letter or a sign being read again, not a habit.
MIN_WORDS, MAX_WORDS = 4, 12
# Used this often inside one chapter, a phrase is worn even if no other chapter has it.
WORN_IN_ONE = 3

_WORD = re.compile(r"\w+(?:['’]\w+)*")
_HEADING = re.compile(r"^#.*$", re.MULTILINE)
# What people say may repeat on purpose. A speech that runs on has no closing mark in its paragraph.
_SPEECH = re.compile(r"[“\"][^”\"\n]*[”\"]?")
_BREAK = re.compile(r"[^\w\s'’-]+|\n+")
_COMMON = frozenset(
    "a an the and or but of to in on at by for with from as is are was were be been it its he she his her hers him "
    "them they their i you we my your me our us that this these those not no had has have do did does so if then than "
    "there here who which what when where how all any one two would could should will can just out up down off into "
    "over back again about before after while until like more some other own".split()
)


def _plain(word: str) -> str:
    return word.casefold().replace("’", "'")


def _is_name(word: str) -> bool:
    return word[0].isupper() and _plain(word).split("'")[0] != "i"


def _phrases(text: str) -> Iterator[tuple[str, ...]]:
    """Runs of narration without names, dates, or speech. Only a sentence may start with a capital."""
    for part in _BREAK.split(_SPEECH.sub("\n", _HEADING.sub("", text))):
        words = _WORD.findall(part)
        usable = [not any(c.isdigit() for c in w) and (at == 0 or not _is_name(w)) for at, w in enumerate(words)]
        plain = [_plain(w) for w in words]
        for start in range(len(words)):
            for end in range(start + 1, min(start + MAX_WORDS + 1, len(words)) + 1):
                if not usable[end - 1]:
                    break
                run = tuple(plain[start:end])
                if len(run) >= MIN_WORDS and sum(word not in _COMMON for word in run) >= 2:
                    yield run


def _ranked(total: Counter[tuple[str, ...]], chapters: Counter[tuple[str, ...]]) -> list[str]:
    """The most widespread phrases first, without the shorter pieces of a longer one.

    Runs one word over the limit stand for quoted passages: they hide their pieces and are not listed.
    """
    kept: list[tuple[str, ...]] = []
    longest: dict[tuple[str, ...], int] = {}
    for phrase in sorted(total, key=len, reverse=True):
        if longest.get(phrase, 0) < total[phrase]:
            if len(phrase) <= MAX_WORDS:
                kept.append(phrase)
            for start in range(len(phrase)):
                for end in range(start + MIN_WORDS, len(phrase) + 1):
                    piece = phrase[start:end]
                    longest[piece] = max(longest.get(piece, 0), total[phrase])
    kept.sort(key=lambda phrase: (-chapters[phrase], -total[phrase], -len(phrase), phrase))
    return [" ".join(phrase) for phrase in kept[:MAX_PHRASES]]


def worn_phrases(chapters: Sequence[str]) -> list[str]:
    """Phrases the chapters already share, or that one of them leans on."""
    counts = [Counter(_phrases(text)) for text in chapters]
    total: Counter[tuple[str, ...]] = Counter()
    spread: Counter[tuple[str, ...]] = Counter()
    for count in counts:
        total.update(count)
        spread.update(count.keys())
    worn = Counter({p: n for p, n in total.items() if spread[p] > 1 or n >= WORN_IN_ONE})
    return _ranked(worn, spread)


def repeated_phrases(draft: str, chapters: Sequence[str]) -> list[str]:
    """Phrases in the draft that a recent chapter also used, or that the draft itself leans on."""
    here = Counter(_phrases(draft))
    counts = [Counter(_phrases(text)) for text in chapters]
    spread = Counter({p: 1 + sum(p in count for count in counts) for p in here})
    again = Counter({
        p: n + sum(count[p] for count in counts) for p, n in here.items() if spread[p] > 1 or n >= WORN_IN_ONE
    })
    return _ranked(again, spread)
