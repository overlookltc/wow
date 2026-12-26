from typing import Any

from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder


_AGENT_L2_MAP: dict[str, list[str]] = {
    "plot-architect": ["World_Codex", "Genre_Engine", "Psycho_Matrix", "Character_Graph", "Story_Graph", "Thematic_Anchor", "POV_Registry", "QA_Thresholds"],
    "narrative-designer": ["Story_Graph", "Character_Graph", "Thematic_Anchor", "POV_Registry", "Timeline_Engine"],
    "character-psychologist": ["Psycho_Matrix", "Character_Graph", "Voice_Fingerprints"],  # no Story_Graph: its audit reaches the writer
    "dialog-specialist": ["Voice_Fingerprints", "Psycho_Matrix", "Character_Graph"],  # no Story_Graph: its lines reach the writer
    "editor": ["Prose_Style_Guide", "Voice_Fingerprints", "Visual_DNA", "World_Codex", "Genre_Engine"],
    "beta-reader": ["World_Codex", "Psycho_Matrix", "Character_Graph", "Story_Graph", "Thematic_Anchor", "POV_Registry", "Timeline_Engine", "QA_Thresholds"],
    "book-critic": ["Thematic_Anchor", "Genre_Engine", "Character_Graph"],  # no Story_Graph: its notes reach the writer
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


def _collect_character_tokens(value: Any) -> list[str]:
    """Extract character names/ids from normal and malformed asset structures."""
    tokens: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            text = item.strip()
            if text:
                tokens.append(text)
        elif isinstance(item, dict):
            known_keys = ("char_id", "character_id", "name", "character", "id")
            found_known = False
            for key in known_keys:
                if key in item:
                    found_known = True
                    visit(item[key])
            if not found_known:
                for key, nested in item.items():
                    if isinstance(key, str) and key.strip():
                        visit(key)
                    visit(nested)
        elif isinstance(item, (list, tuple, set)):
            for nested in item:
                visit(nested)

    visit(value)
    return tokens


def _extract_active_characters(task_input: dict[str, Any]) -> list[str]:
    characters: list[str] = []
    bs = task_input.get("beat_sheet", {})
    if isinstance(bs, dict):
        assets = bs.get("character_assets_used", [])
        characters.extend(_collect_character_tokens(assets))
    # Preserve deterministic order while dropping duplicates.
    return list(dict.fromkeys(characters))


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

        hits = self.l3b.search(query, top_k=10)
        active_characters = set(_extract_active_characters(task_input))
        if not active_characters:
            return hits
        try:
            nodes = self.l2.read_payload("Character_Graph").get("nodes", [])
        except Exception:
            nodes = []
        if isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                char_id = node.get("char_id")
                name = node.get("name")
                if isinstance(char_id, str) and char_id in active_characters and isinstance(name, str) and name:
                    active_characters.add(name)
                elif isinstance(name, str) and name in active_characters and isinstance(char_id, str) and char_id:
                    active_characters.add(char_id)

        filtered: list[dict[str, Any]] = []
        for hit in hits:
            if not isinstance(hit, dict) or hit.get("partition") != "events":
                filtered.append(hit)
                continue
            metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
            chars_value = hit.get("characters")
            if chars_value is None and "characters_involved" in hit:
                chars_value = hit.get("characters_involved")
            if chars_value is None:
                chars_value = metadata.get("characters")
            if chars_value is None and "characters_involved" in metadata:
                chars_value = metadata.get("characters_involved")
            if chars_value is None:
                # No character metadata: keep the hit rather than discarding it.
                filtered.append(hit)
                continue
            hit_characters = set(_collect_character_tokens(chars_value))
            if hit_characters & active_characters:
                filtered.append(hit)
        return filtered[:10]
