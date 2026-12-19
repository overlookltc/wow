import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


def validate_path_segment(value: str, *, field_name: str) -> str:
    if not value or value in {".", ".."}:
        raise ValueError(f"invalid path segment for {field_name}")
    if "/" in value or "\\" in value:
        raise ValueError(f"invalid path segment for {field_name}")
    return value


def safe_join(root: Path, *segments: str) -> Path:
    path = root
    for index, segment in enumerate(segments):
        validated = validate_path_segment(segment, field_name=f"segment_{index}")
        path = path / validated
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValueError("resolved path escapes root")
    return resolved_path


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse Markdown frontmatter. Returns (metadata_dict, body_text)."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, Any] = {}
    for line in parts[1].strip().splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, parts[2].strip()


def extract_json(raw: str) -> str:
    """Resiliently extract JSON from LLM output.

    Handles:
    - JSON wrapped in ```json ... ``` code blocks
    - JSON with explanatory preamble/postamble
    - Clean JSON (returned as-is)
    """
    if not raw:
        return raw
    # Try markdown code block: ```json ... ```
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        return m.group(1).strip()
    # Find first { to last }
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return raw[start : end + 1]
    return raw


def atomic_write_json(path: Path, data: dict[str, Any], indent: int = 2, ensure_ascii: bool = True) -> None:
    """Write JSON data atomically using a unique temp file in the same directory."""
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=indent, ensure_ascii=ensure_ascii)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
