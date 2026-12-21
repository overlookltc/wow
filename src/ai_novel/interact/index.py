import json
import logging
import os
from pathlib import Path

from filelock import FileLock

from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)


def _get_index_path(workspace: Path | str | None = None) -> Path:
    """Resolve the interact index path from an explicit workspace or env."""
    if workspace is not None:
        root = Path(workspace).resolve()
    else:
        root = Path(os.environ.get("AI_NOVEL_WORKSPACE") or "workspace").resolve()
    return root / ".interact_index.json"


def _load_index(workspace: Path | str | None = None) -> dict:
    index_path = _get_index_path(workspace)
    if not index_path.exists():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        logger.warning(
            "Failed to read interact index %s; using empty index",
            index_path,
            exc_info=True,
        )
        return {}
    if not isinstance(data, dict):
        logger.warning(
            "Interact index %s root is not an object; using empty index", index_path
        )
        return {}
    for key in ("choices", "polls"):
        if key in data and not isinstance(data[key], dict):
            logger.warning(
                "Interact index %s bucket %r is not an object; dropping it",
                index_path,
                key,
            )
            data[key] = {}
    return data


def _save_index(index: dict, workspace: Path | str | None = None) -> None:
    index_path = _get_index_path(workspace)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(index_path, index, indent=2, ensure_ascii=False)


def _update_index(mutate, workspace: Path | str | None = None) -> None:
    index_path = _get_index_path(workspace)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index_path) + ".lock"):
        index = _load_index(workspace)
        mutate(index)
        _save_index(index, workspace)


def register_choice(choice_id: str, project_id: str, workspace: Path | str | None = None) -> None:
    def add(index: dict) -> None:
        choices = index.setdefault("choices", {})
        choices[choice_id] = project_id
    _update_index(add, workspace=workspace)


def get_choice_project(choice_id: str, workspace: Path | str | None = None) -> str | None:
    return _load_index(workspace=workspace).get("choices", {}).get(choice_id)


def register_poll(poll_id: str, project_id: str, workspace: Path | str | None = None) -> None:
    def add(index: dict) -> None:
        polls = index.setdefault("polls", {})
        polls[poll_id] = project_id
    _update_index(add, workspace=workspace)


def get_poll_project(poll_id: str, workspace: Path | str | None = None) -> str | None:
    return _load_index(workspace=workspace).get("polls", {}).get(poll_id)


def remove_project(project_id: str, workspace: Path | str | None = None) -> None:
    def drop(index: dict) -> None:
        for key in ("choices", "polls"):
            bucket = index.get(key)
            if isinstance(bucket, dict):
                index[key] = {k: v for k, v in bucket.items() if v != project_id}

    _update_index(drop, workspace=workspace)
