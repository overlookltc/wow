"""Find Chinese, Japanese, or Korean text in a chapter that must be in English."""
from __future__ import annotations

import logging
import re
from typing import Any

from ai_novel.agents.summary_parser import coerce_chapter_summary
from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
from ai_novel.models import BeatSheet
from ai_novel.utils import default_chapter_title

logger = logging.getLogger(__name__)

# After one revision, up to this many characters may stay: a shop sign or a name the story needs
# on the page must not suspend a book. More means that the chapter is not in English.
MAX_FOREIGN_CHARS = 10
_QUOTED_PASSAGES = 5
_CONTEXT = 20
# Letters and full-width punctuation. Accents, curly quotes, dashes, and arrows are not in here.
_FOREIGN = re.compile(
    "[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef"
    "\U00020000-\U0003ffff]+"
)


def count_foreign(value: Any) -> int:
    """How many such characters the texts in ``value`` hold. A sign shown again counts once."""
    return sum(len(run) for run in {run for text in _texts(value) for run in _FOREIGN.findall(text)})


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


def drop_foreign(value: Any) -> Any:
    """``value`` without the texts that are not in English, or None if that is all it was."""
    if isinstance(value, dict):
        kept = {key: drop_foreign(item) for key, item in value.items() if _is_english(key)}
        return {key: item for key, item in kept.items() if item is not None or value[key] is None}
    if isinstance(value, (list, tuple)):
        pairs = [(item, drop_foreign(item)) for item in value]
        return [kept for item, kept in pairs if kept == item or kept]
    return value if _is_english(value) else None


def _is_english(value: Any) -> bool:
    """False for a foreign text, true for an English one that quotes a sign or a name."""
    if not isinstance(value, str):
        return True
    return count_foreign(value) <= min(MAX_FOREIGN_CHARS, len(re.findall("[A-Za-z]+", value)))


def in_english(result: dict[str, Any]) -> dict[str, Any]:
    """A finished chapter without the parts of its title, plan, and record that are not in English.

    Readers see the title and the plot choice, and later chapters are written from the rest.
    """
    seq = result["chapter_seq"]
    chapter_id = f"CH_{seq:03d}"
    cleaned = {**result}
    for key in ("n3_character_audit", "n4_narrative_decision"):
        if key in result:
            cleaned[key] = drop_foreign(result[key])
    beat, record = result.get("n5_beat_sheet"), result.get("chapter_summary")
    title = ""
    if beat is not None:
        plan = beat.model_dump()
        kept = drop_foreign(plan)
        if count_foreign(beat.chapter_title):
            kept["chapter_title"] = ""
        if kept.get("plot_choice") != plan["plot_choice"]:
            kept["has_plot_choice"] = False  # half a question is worse than none
        if kept != plan:
            beat = BeatSheet.model_validate({"chapter_id": chapter_id, "structural_role": "", **kept})
            cleaned["n5_beat_sheet"] = beat
        title = beat.chapter_title
    if record is not None:
        written = record.model_dump()
        kept = drop_foreign(written)
        if count_foreign(record.title):
            kept["title"] = ""
        if written["summary_200"] and not kept.get("summary_200") and beat is not None:
            derived = derive_chapter_summary(beat.model_dump(), None, chapter_id)
            kept["summary_200"] = derived.summary_200 if derived else ""
        if kept != written:
            record, _ = coerce_chapter_summary(kept, chapter_id)
            cleaned["chapter_summary"] = record
        title = title or record.title
    lines = result["n7_prose"].split("\n")
    for number, line in enumerate(lines[:5]):
        if line.startswith("#") and count_foreign(line):
            lines[number] = f"# {default_chapter_title(seq)}" + (f": {title}" if title else "")
    cleaned["n7_prose"] = "\n".join(lines)
    changed = [key for key in cleaned if cleaned[key] != result[key]]
    if not changed:
        return result
    logger.warning("Chapter %s: left out what was not in English in %s", seq, ", ".join(changed))
    return cleaned


def _texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts(item)]
    return []
