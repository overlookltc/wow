import json
import logging
from pathlib import Path
from typing import Any


from ai_novel.models import AMSDocument
from ai_novel.utils import atomic_write_json


def is_ams_document(document: dict[str, Any]) -> bool:
    return (
        isinstance(document.get("payload"), dict)
        and "ams_version" in document
        and "module_name" in document
    )


def read_ams_envelope(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if isinstance(document, dict) and is_ams_document(document):
        return document
    return None


def coerce_ams_business(
    document: dict[str, Any],
    defaults: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return the AMS envelope, if any, and the business dict callers mutate.

    Init writes Timeline_Engine and POV_Registry as AMS documents whose business
    fields live under payload. Older files are a bare business dict.
    """
    if is_ams_document(document):
        business = document["payload"]
        envelope: dict[str, Any] | None = document
    else:
        business = document
        envelope = None
    for key, value in defaults.items():
        if key not in business:
            business[key] = value
    return envelope, business


class L2Store:
    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.l2_dir = self.root / "l2_nusg"
        self.l2_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, module_name: str) -> Path:
        return self.l2_dir / f"{module_name}.json"

    def write(self, doc: AMSDocument) -> None:
        path = self._path(doc.module_name)
        atomic_write_json(path, json.loads(doc.model_dump_json(indent=2)), ensure_ascii=False)

    def read(self, module_name: str) -> AMSDocument | None:
        path = self._path(module_name)
        if not path.exists():
            return None
        try:
            return AMSDocument.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            logging.getLogger(__name__).warning("Failed to read L2 module '%s' from %s", module_name, path, exc_info=True)
            return None

    def read_payload(self, module_name: str) -> dict[str, Any]:
        doc = self.read(module_name)
        return doc.payload if doc else {}

    def list_modules(self) -> list[str]:
        return [p.stem for p in self.l2_dir.glob("*.json")]

    def filter(self, module_name: str, **kwargs: Any) -> dict[str, Any]:
        payload = self.read_payload(module_name)
        if module_name == "Character_Graph":
            characters = kwargs.get("characters")
            if characters:
                nodes = payload.get("nodes", [])
                char_set = set(characters)
                matched = [
                    n for n in nodes
                    if isinstance(n, dict)
                    and (n.get("char_id") in char_set or n.get("name") in char_set)
                ]
                if matched:
                    matched_ids = {
                        cid for n in matched
                        if isinstance((cid := n.get("char_id")), str) and cid
                    }
                    payload["nodes"] = matched
                    edges = payload.get("edges", [])
                    if not isinstance(edges, list):
                        edges = []
                    payload["edges"] = [
                        e for e in edges
                        if isinstance(e, dict)
                        and (e.get("from_id") in matched_ids or e.get("to_id") in matched_ids)
                    ]
        return payload

    def init_defaults(self, _project_id: str) -> None:
        defaults = [
            AMSDocument(agent_id="world-builder", module_name="World_Codex", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="genre-specialist", module_name="Genre_Engine", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="character-psychologist", module_name="Psycho_Matrix", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="narrative-designer", module_name="Story_Graph", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="dialog-specialist", module_name="Voice_Fingerprints", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="editor", module_name="Prose_Style_Guide", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="beta-reader", module_name="QA_Thresholds", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="book-critic", module_name="Thematic_Anchor", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="cover-designer", module_name="Visual_DNA", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="character-psychologist", module_name="Character_Graph", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="timeline-engine", module_name="Timeline_Engine", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
            AMSDocument(agent_id="pov-registry", module_name="POV_Registry", module_type="L2_GLOBAL_STATE", updated_by="system", payload={}),
        ]
        for doc in defaults:
            self.write(doc)
