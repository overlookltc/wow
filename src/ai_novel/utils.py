import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

MAX_PATH_SEGMENT_BYTES = 128


class InvalidManifestError(ValueError):
    """Project directory/manifest violates the workspace boundary contract."""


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


def load_manifest_json(project_dir: Path) -> dict[str, Any]:
    """Read a project manifest's raw JSON object without following symlinks."""
    project_dir = Path(project_dir)
    if project_dir.is_symlink():
        raise InvalidManifestError(
            f"symlink project directory is not allowed: {project_dir.name}"
        )
    manifest_path = project_dir / "manifest.json"
    if manifest_path.is_symlink():
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: symlink manifest.json is not allowed"
        )
    if not manifest_path.is_file():
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: manifest.json is missing or not a regular file"
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: manifest JSON must be an object"
        )
    return data


def validate_manifest_identity(project_dir: Path, manifest_data: dict[str, Any]) -> str:
    """Enforce Option A: manifest.project_id is a safe segment equal to dir.name."""
    project_dir = Path(project_dir)
    project_id = manifest_data.get("project_id")
    if not isinstance(project_id, str) or not project_id:
        raise InvalidManifestError(
            f"invalid manifest.project_id for {project_dir.name}: missing or not a string"
        )
    try:
        validate_path_segment(project_id, field_name="project_id")
    except ValueError as exc:
        raise InvalidManifestError(
            f"invalid manifest.project_id {project_id!r}: {exc}"
        ) from exc
    if project_id != project_dir.name:
        raise InvalidManifestError(
            f"invalid manifest.project_id {project_id!r}: does not match project directory {project_dir.name!r}"
        )
    return project_id


def load_manifest_data(project_dir: Path) -> dict[str, Any]:
    """Load raw manifest JSON and validate Option A identity."""
    data = load_manifest_json(project_dir)
    validate_manifest_identity(project_dir, data)
    return data


def load_project_manifest(project_dir: Path):
    """Parse and validate a full ProjectManifest under Option A."""
    from ai_novel.models import ProjectManifest

    project_dir = Path(project_dir)
    data = load_manifest_data(project_dir)
    try:
        return ProjectManifest.model_validate(data)
    except Exception as exc:
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: {exc}"
        ) from exc


def read_manifest_current_chapter(project_dir: Path) -> int:
    """Read manifest.progress.current_chapter safely, defaulting to 0."""
    data = load_manifest_data(project_dir)
    progress = data.get("progress", {})
    if not isinstance(progress, dict):
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: progress must be an object"
        )
    raw = progress.get("current_chapter", 0)
    if raw is None:
        raw = 0
    if isinstance(raw, bool):
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: current_chapter must be an integer"
        )
    try:
        current = int(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: current_chapter must be an integer"
        ) from exc
    if current < 0:
        raise InvalidManifestError(
            f"invalid manifest for {project_dir.name}: current_chapter must be non-negative"
        )
    return current


def read_manifest_project_id(project_dir: Path) -> str | None:
    """Return a validated manifest.project_id, or None if the manifest is invalid."""
    try:
        return validate_manifest_identity(project_dir, load_manifest_json(project_dir))
    except (OSError, ValueError):
        return None


def iter_safe_project_dirs(workspace: Path) -> list[Path]:
    """Return Option A-valid project directories under workspace, never following symlinks."""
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
            validate_path_segment(entry.name, field_name="project_id")
            project_dir = safe_join(workspace, entry.name)
            load_manifest_data(project_dir)
        except (OSError, ValueError):
            continue
        project_dirs.append(project_dir)
    return project_dirs


def resolve_project_location(workspace: Path, project_id: str) -> tuple[Path, str] | None:
    """Resolve a project strictly by direct directory name under Option A.

    Returns (project_dir, project_id) when the directory exists and its manifest
    is valid; None when the directory or manifest is missing. Raises ValueError
    for unsafe/overlong ids and InvalidManifestError for symlink project dirs,
    symlink manifests, corrupt JSON, or manifest.project_id != directory name.
    """
    workspace = Path(workspace)
    validate_path_segment(project_id, field_name="project_id")

    direct_raw = workspace / project_id
    if direct_raw.is_symlink():
        raise InvalidManifestError(
            f"symlink project directory is not allowed: {project_id}"
        )
    direct = safe_join(workspace, project_id)
    if not direct.exists() or not direct.is_dir():
        return None
    manifest_path = direct / "manifest.json"
    if manifest_path.is_symlink():
        raise InvalidManifestError(
            f"invalid manifest for {project_id}: symlink manifest.json is not allowed"
        )
    if not manifest_path.exists():
        return None
    load_manifest_data(direct)
    return direct, project_id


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
