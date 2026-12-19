from typing import Any

from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder


_AGENT_L2_MAP: dict[str, list[str]] = {
    "plot-architect": ["World_Codex", "Genre_Engine", "Psycho_Matrix", "Character_Graph", "Story_Graph", "Thematic_Anchor"],
    "narrative-designer": ["Story_Graph", "Character_Graph", "Thematic_Anchor"],
    "character-psychologist": ["Psycho_Matrix", "Character_Graph", "Voice_Fingerprints", "Story_Graph"],
    "dialog-specialist": ["Voice_Fingerprints", "Psycho_Matrix", "Character_Graph", "Story_Graph"],
    "editor": ["Prose_Style_Guide", "Voice_Fingerprints", "Visual_DNA", "World_Codex", "Genre_Engine"],
    "beta-reader": ["World_Codex", "Psycho_Matrix", "Character_Graph", "Story_Graph", "Thematic_Anchor"],
    "book-critic": ["Thematic_Anchor", "Genre_Engine", "Character_Graph", "Story_Graph"],
    "cover-designer": ["Genre_Engine", "World_Codex", "Psycho_Matrix", "Character_Graph", "Visual_DNA"],
}


def build_l3_query(agent_id: str, task_input: dict[str, Any]) -> str:
    terms = _flatten_task_terms(task_input)
    hints = {
        "editor": "prose",
        "dialog-specialist": "dialog",
        "book-critic": "theme",
        "beta-reader": "prose",
        "plot-architect": "plot",
        "narrative-designer": "plot",
        "character-psychologist": "character",
        "cover-designer": "visual",
    }
    hint = hints.get(agent_id, "")
    return " ".join([hint, *terms]).strip()


def _flatten_task_terms(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, list):
        terms: list[str] = []
        for item in value:
            terms.extend(_flatten_task_terms(item))
        return terms
    if isinstance(value, dict):
        terms: list[str] = []
        for v in value.values():
            terms.extend(_flatten_task_terms(v))
        return terms
    return []


def _extract_active_characters(task_input: dict[str, Any]) -> list[str]:
    characters: list[str] = []
    n4 = task_input.get("n4_decision", {})
    if isinstance(n4, dict):
        pass
    bs = task_input.get("beat_sheet", {})
    if isinstance(bs, dict):
        assets = bs.get("character_assets_used", [])
        if isinstance(assets, list):
            characters.extend(assets)
    return list(set(characters))


class L0Selector:
    """Selective context recall — computes the precise working set for each
    agent based on task context, avoiding full L2 dumps."""

    def __init__(self, l2_store: L2Store, l1_compressor: L1Compressor, l3_builder: L3Builder):
        self.l2 = l2_store
        self.l1c = l1_compressor
        self.l3b = l3_builder

    def get_working_set(
        self,
        agent_id: str,
        task_input: dict[str, Any],
    ) -> dict[str, Any]:
        l2_slices = self._get_l2_slices(agent_id, task_input)
        l1_history = self.l1c.get_leveled_history()
        l3_injections = self._get_l3_injections(agent_id, task_input)

        return {
            "l2_slices": l2_slices,
            "l1_history": l1_history,
            "l3_injections": l3_injections,
        }

    def _get_l2_slices(self, agent_id: str, task_input: dict[str, Any]) -> dict[str, Any]:
        modules = _AGENT_L2_MAP.get(agent_id, ["World_Codex"])
        slices: dict[str, Any] = {}
        active_chars = _extract_active_characters(task_input)
        for mod in modules:
            if mod == "Character_Graph" and active_chars:
                payload = self.l2.filter("Character_Graph", characters=active_chars)
            else:
                payload = self.l2.read_payload(mod)
            slices[mod] = payload
        return slices

    def _get_l3_injections(self, agent_id: str, task_input: dict[str, Any]) -> list[dict[str, Any]]:
        query = build_l3_query(agent_id, task_input)
        if not query:
            return []

        filters: dict[str, Any] | None = None
        active_chars = _extract_active_characters(task_input)
        if active_chars:
            filters = {"characters": active_chars}

        return self.l3b.search(query, top_k=10, filter_dict=filters)
