"""Phrases that recur word for word across recent chapters.

Each chapter is written without sight of the earlier ones, so a gesture that suits a character
comes back again and again. Counting the words shows it without asking the model.
Speech is compared on its own: a line that someone says twice, chapters apart, reads as a slip.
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
MAX_LINES = 10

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


def _spoken(text: str) -> Iterator[tuple[str, ...]]:
    for speech in _SPEECH.findall(_HEADING.sub("", text)):
        yield tuple(_plain(word) for word in _WORD.findall(speech))


def repeated_lines(draft: str, chapters: Sequence[str]) -> list[str]:
    """Words that people say in the draft and that someone said in a recent chapter, longest first.

    Punctuation is left out, because a line that comes back is often broken up differently.
    """
    said = {line[at:at + MIN_WORDS] for text in chapters for line in _spoken(text) for at in range(len(line) - MIN_WORDS + 1)}
    found: dict[tuple[str, ...], None] = {}
    for line in _spoken(draft):
        at = 0
        while at + MIN_WORDS <= len(line):
            end = at
            while line[end:end + MIN_WORDS] in said:
                end += 1
            run = line[at:end + MIN_WORDS - 1]
            if end > at and sum(word not in _COMMON for word in run) >= 2:
                found[run] = None
            at = max(end, at + 1)
    return [" ".join(run) for run in sorted(found, key=len, reverse=True)[:MAX_LINES]]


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


MIN_NEGATED_ACTIONS = 3
MAX_NEGATED_ACTIONS = 12

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)\s+")
_DID_NOT = re.compile(r"(?:(?P<prev>[A-Za-z'’]+)\s+)?\b(?:did\s+not|didn['’]t)\s+(?:(?:even|still|yet)\s+)?(?P<verb>[A-Za-z]+)\b", re.IGNORECASE)
_HAD_NOT = re.compile(r"(?:(?P<prev>[A-Za-z'’]+)\s+)?\b(?:had\s+not|hadn['’]t)\s+(?:(?:even|still|yet)\s+)?(?P<verb>[A-Za-z]+)\b", re.IGNORECASE)
_SAID_NOTHING = re.compile(r"\b(?:said|answered|replied)\s+nothing\b", re.IGNORECASE)
_MADE_NO = re.compile(r"\bmade\s+no\s+(?P<noun>[A-Za-z]+)\b", re.IGNORECASE)
_IMPERSONAL = frozenset({"it", "that", "this", "there"})
_NON_ACTION_VERBS = frozenset({
    "be", "have", "know", "want", "think", "believe", "understand", "remember", "realize", "realise",
    "feel", "care", "mind", "expect", "mean", "need", "like", "love", "hate", "trust", "doubt",
    "wonder", "hope", "wish", "suspect", "recognize", "recognise", "seem", "appear", "matter",
    "belong", "exist", "happen", "fit", "match", "last", "work",
})
_NON_ACTION_PARTICIPLES = frozenset({
    "been", "had", "known", "wanted", "thought", "believed", "understood", "remembered", "realized",
    "realised", "felt", "cared", "minded", "expected", "meant", "needed", "liked", "loved", "hated",
    "trusted", "doubted", "wondered", "hoped", "wished", "suspected", "recognized", "recognised",
    "seemed", "appeared", "mattered", "belonged", "existed", "happened", "fitted", "matched",
    "lasted", "worked",
})
_NEGATED_MADE_NOUNS = frozenset({
    "move", "motion", "sign", "sound", "noise", "effort", "attempt", "reply", "answer", "response",
    "gesture", "offer", "comment", "protest", "step",
})


def _is_negated_action(sentence: str) -> bool:
    if _SAID_NOTHING.search(sentence):
        return True
    for match in _DID_NOT.finditer(sentence):
        prev = (match.group("prev") or "").casefold()
        verb = match.group("verb").casefold()
        if prev not in _IMPERSONAL and verb not in _NON_ACTION_VERBS:
            return True
    for match in _HAD_NOT.finditer(sentence):
        prev = (match.group("prev") or "").casefold()
        participle = match.group("verb").casefold()
        if prev not in _IMPERSONAL and participle not in _NON_ACTION_PARTICIPLES:
            return True
    for match in _MADE_NO.finditer(sentence):
        if match.group("noun").casefold() in _NEGATED_MADE_NOUNS:
            return True
    return False


def negated_actions(draft: str) -> list[str]:
    """Narration sentences describing what someone does not do, when there are more than three."""
    narration = _SPEECH.sub("\n", _HEADING.sub("", draft))
    found: list[str] = []
    for block in narration.splitlines():
        for raw in _SENTENCE_SPLIT.split(block):
            sentence = " ".join(raw.split())
            if sentence and _is_negated_action(sentence):
                found.append(sentence)
    return found[:MAX_NEGATED_ACTIONS] if len(found) > MIN_NEGATED_ACTIONS else []


def repeated_phrases(draft: str, chapters: Sequence[str]) -> list[str]:
    """Phrases in the draft that a recent chapter also used, or that the draft itself leans on."""
    here = Counter(_phrases(draft))
    counts = [Counter(_phrases(text)) for text in chapters]
    spread = Counter({p: 1 + sum(p in count for count in counts) for p in here})
    again = Counter({
        p: n + sum(count[p] for count in counts) for p, n in here.items() if spread[p] > 1 or n >= WORN_IN_ONE
    })
    return _ranked(again, spread)
