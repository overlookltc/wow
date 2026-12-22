import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

MAX_PATH_SEGMENT_BYTES = 128
PROJECT_ID_CHARS = 40
DEFAULT_NICKNAME = "A Quiet Reader"

# PostgreSQL text/jsonb rejects NUL, and a lone surrogate cannot be encoded as UTF-8.
_UNSTORABLE_CHARS = re.compile("[\x00\ud800-\udfff]")


def strip_unstorable_chars(text: str) -> str:
    """Drop characters from LLM text that PostgreSQL cannot store."""
    return _UNSTORABLE_CHARS.sub("", text)


def default_chapter_title(seq: int) -> str:
    """What readers see when a chapter has no title of its own."""
    return f"Chapter {seq}"


# A period after one of these, or after an initial, does not end a sentence. "No." is left out:
# in fiction it is far more often an answer than a number.
_ABBREVIATION = re.compile(
    r"(?:^|[\s(\"'“‘])(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Prof|Rev|Capt|Lt|Sgt|Det|Gen|Col|Gov|Sen|Mt|Ft|vs|[ap]\.m|(?:[A-Z]\.)*[A-Z])\.$"
)


def sentence_ends(text: str) -> list[int]:
    """Where each sentence stops, including its closing quotes."""
    return [
        match.end()
        for match in re.finditer(r"[.!?…]+[\"'”’)]*(?=\s|$)", text)
        if match.group()[0] != "." or not _ABBREVIATION.search(text[max(0, match.start() - 8):match.start() + 1])
    ]


def shorten(text: str, limit: int) -> str:
    """Cut at the end of a sentence if one falls in the second half, otherwise between words."""
    if len(text) <= limit:
        return text
    end = max((end for end in sentence_ends(text) if end <= limit), default=0)
    if end > limit // 2:
        return text[:end]
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:.") + "…"


def is_placeholder(text: str) -> bool:
    """True for a value such as "<name>" that a model copied from its prompt."""
    return re.fullmatch(r"<[^<>]*>", text.strip()) is not None


def validate_path_segment(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError(f"invalid path segment for {field_name}")
    if "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"invalid path segment for {field_name}")
    if len(value.encode("utf-8")) > MAX_PATH_SEGMENT_BYTES:
        raise ValueError(f"path segment too long for {field_name}")
    return value


def project_id_from(text: str) -> str:
    """A new book's ID: lower-case ASCII words, cut between words. Readers see it in links."""
    plain = re.sub("['’\u0300-\u036f]", "", unicodedata.normalize("NFKD", text.lower()))
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", plain)
    if not words:
        return f"untitled_{hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()[:8]}"
    project_id = words[0][:PROJECT_ID_CHARS].rstrip("-")
    for word in words[1:]:
        if len(project_id) + 1 + len(word) > PROJECT_ID_CHARS:
            break
        project_id = f"{project_id}_{word}"
    return project_id


def safe_join(root: Path, *segments: str) -> Path:
    root = Path(root)
    path = root
    for index, segment in enumerate(segments):
        validated = validate_path_segment(segment, field_name=f"segment_{index}")
        path = path / validated
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise ValueError("resolved path escapes root")
    return resolved_path


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse Markdown frontmatter. Returns (metadata_dict, body_text)."""
    if not isinstance(text, str):
        return {}, str(text)
    lines = text.splitlines(keepends=True)
    if not lines or not re.fullmatch(r"---\s*", lines[0].rstrip("\r\n")):
        return {}, text
    end_index = None
    for index in range(1, len(lines)):
        if re.fullmatch(r"---\s*", lines[index].rstrip("\r\n")):
            end_index = index
            break
    if end_index is None:
        return {}, text
    header_text = "".join(lines[1:end_index])
    body = "".join(lines[end_index + 1:]).strip()
    meta: dict[str, Any] = {}
    for line in header_text.strip().splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, body


def _json_priority(data: dict | list) -> int:
    if isinstance(data, dict):
        return 2

    def contains_dict(items: list) -> bool:
        return any(
            isinstance(item, dict)
            or (isinstance(item, list) and contains_dict(item))
            for item in items
        )

    if data and contains_dict(data):
        return 2
    return 1


def _reject_json_constant(constant: str) -> None:
    raise ValueError(f"invalid JSON constant: {constant}")


def _parse_finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):  # e.g. 1e999
        raise ValueError(f"non-finite JSON number: {literal}")
    return value


def _strip_unstorable_json(value: Any) -> Any:
    """Clean parsed strings too: a ``\\u0000`` escape only becomes NUL after decoding."""
    if isinstance(value, str):
        return strip_unstorable_chars(value)
    if isinstance(value, list):
        return [_strip_unstorable_json(item) for item in value]
    if isinstance(value, dict):
        return {strip_unstorable_chars(k): _strip_unstorable_json(v) for k, v in value.items()}
    return value


def extract_json(raw: str) -> dict | list | None:
    """Resiliently extract a JSON object/array from LLM output."""
    text = strip_unstorable_chars(raw) if isinstance(raw, str) else ""
    if not text:
        return None

    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(text)

    decoder = json.JSONDecoder(
        parse_constant=_reject_json_constant, parse_float=_parse_finite_float
    )
    best: dict | list | None = None
    best_priority = -1
    for candidate in candidates:
        pos = 0
        length = len(candidate)
        while pos < length:
            obj_pos = candidate.find("{", pos)
            arr_pos = candidate.find("[", pos)
            if obj_pos < 0:
                start = arr_pos
            elif arr_pos < 0:
                start = obj_pos
            else:
                start = min(obj_pos, arr_pos)
            if start < 0:
                break
            try:
                data, end = decoder.raw_decode(candidate, start)
            except (json.JSONDecodeError, ValueError):
                pos = start + 1
                continue
            if isinstance(data, (dict, list)):
                priority = _json_priority(data)
                if priority > best_priority:
                    best = data
                    best_priority = priority
                    if priority == 2:
                        return _strip_unstorable_json(best)
            pos = end if end > start else start + 1
    return _strip_unstorable_json(best)
