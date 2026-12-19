import json
import os
import tempfile
from pathlib import Path

from filelock import FileLock


def _get_index_path() -> Path:
    """Resolve the interact index path from the workspace root."""
    workspace = Path(os.environ.get("AI_NOVEL_WORKSPACE", "workspace")).resolve()
    return workspace / ".interact_index.json"


def _load_index() -> dict:
    index_path = _get_index_path()
    if not index_path.exists():
        return {}
    return json.loads(index_path.read_text(encoding="utf-8"))


def _save_index(index: dict) -> None:
    index_path = _get_index_path()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=index_path.parent, delete=False
    )
    tmp.write(json.dumps(index, indent=2, ensure_ascii=False))
    tmp.close()
    os.replace(tmp.name, index_path)


def _update_index(mutate) -> None:
    index_path = _get_index_path()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index_path) + ".lock"):
        index = _load_index()
        mutate(index)
        _save_index(index)


def register_choice(choice_id: str, project_id: str) -> None:
    def add(index: dict) -> None:
        choices = index.setdefault("choices", {})
        choices[choice_id] = project_id
    _update_index(add)


def get_choice_project(choice_id: str) -> str | None:
    return _load_index().get("choices", {}).get(choice_id)


def register_poll(poll_id: str, project_id: str) -> None:
    def add(index: dict) -> None:
        polls = index.setdefault("polls", {})
        polls[poll_id] = project_id
    _update_index(add)


def get_poll_project(poll_id: str) -> str | None:
    return _load_index().get("polls", {}).get(poll_id)


def remove_project(project_id: str) -> None:
    def drop(index: dict) -> None:
        for key in ("choices", "polls"):
            bucket = index.get(key)
            if isinstance(bucket, dict):
                index[key] = {k: v for k, v in bucket.items() if v != project_id}

    _update_index(drop)
