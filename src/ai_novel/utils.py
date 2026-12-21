import json
import re
from pathlib import Path
from typing import Any

MAX_PATH_SEGMENT_BYTES = 128


def validate_path_segment(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError(f"invalid path segment for {field_name}")
    if "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"invalid path segment for {field_name}")
    if len(value.encode("utf-8")) > MAX_PATH_SEGMENT_BYTES:
        raise ValueError(f"path segment too long for {field_name}")
    return value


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


def extract_json(raw: str) -> dict | list | None:
    """Resiliently extract a JSON object/array from LLM output."""
    text = raw if isinstance(raw, str) else ""
    if not text:
        return None

    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(text)

    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)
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
                        return best
            pos = end if end > start else start + 1
    return best
