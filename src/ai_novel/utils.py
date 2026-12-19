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
    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise ValueError("resolved path escapes root")
    return resolved_path


def read_manifest_project_id(project_dir: Path) -> str | None:
    """Read a safe manifest.project_id without ever following symlinks.

    Returns None when the manifest is missing, a symlink, unparseable, not a
    JSON object, or carries an unsafe project_id.
    """
    manifest_path = Path(project_dir) / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    project_id = data.get("project_id")
    if not isinstance(project_id, str):
        return None
    try:
        validate_path_segment(project_id, field_name="project_id")
    except ValueError:
        return None
    return project_id


def iter_safe_project_dirs(workspace: Path) -> list[Path]:
    """Return valid project directories under workspace without following symlinks."""
    workspace = Path(workspace)
    if workspace.is_symlink() or not workspace.is_dir():
        return []
    try:
        entries = sorted(workspace.iterdir(), key=lambda path: path.name)
    except OSError:
        return []
    project_dirs: list[Path] = []
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            project_dir = safe_join(workspace, entry.name)
            manifest_path = project_dir / "manifest.json"
            if manifest_path.is_symlink() or not manifest_path.is_file():
                continue
        except (OSError, ValueError):
            continue
        project_dirs.append(project_dir)
    return project_dirs


def resolve_project_location(workspace: Path, project_id: str) -> tuple[Path, str] | None:
    """Locate a project directory by directory name or canonical manifest id.

    Directory names are preferred for filesystem lookup. If no such directory
    exists, safely scan workspace project directories (no symlinks) and match
    the parseable manifest's project_id. Returns (project_dir, canonical_id),
    where canonical_id is manifest.project_id when valid, otherwise the
    requested directory name. Raises ValueError for unsafe/traversal ids.
    """
    workspace = Path(workspace)
    validate_path_segment(project_id, field_name="project_id")

    direct_raw = workspace / project_id
    if direct_raw.is_symlink():
        raise ValueError(f"symlink project directory is not allowed: {project_id}")
    direct = safe_join(workspace, project_id)
    manifest_path = direct / "manifest.json"
    if direct.is_dir() and manifest_path.is_file() and not manifest_path.is_symlink():
        canonical = read_manifest_project_id(direct) or project_id
        return direct, canonical

    matches: list[tuple[Path, str]] = []
    for project_dir in iter_safe_project_dirs(workspace):
        manifest_id = read_manifest_project_id(project_dir)
        if manifest_id == project_id:
            matches.append((project_dir, manifest_id))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(sorted(project_dir.name for project_dir, _ in matches))
        raise ValueError(
            f"ambiguous project_id {project_id!r}: matched project directories: {names}"
        )
    return None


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


def atomic_write_json(path: Path, data: Any, indent: int = 2, ensure_ascii: bool = True) -> None:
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
