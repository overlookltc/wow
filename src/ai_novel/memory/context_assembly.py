import json
from collections.abc import Collection
from typing import Any


from ai_novel.memory.earlier_text import EarlierText
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder, extract_chapter_seq
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.selector import L0Selector


def _format_collection(value: Any, *, separator: str = ", ", limit: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    items = value if isinstance(value, (list, tuple)) else [value]
    formatted: list[str] = []
    for item in items[:limit]:
        if isinstance(item, dict):
            label = item.get("name") or item.get("label")
            formatted.append(str(label) if label is not None else str(item))
        elif item is not None:
            formatted.append(str(item))
    return separator.join(formatted)


def _format_world_codex(payload: dict[str, Any]) -> str:
    parts = []
    setting = payload.get("setting", "")
    if setting:
        parts.append(f"The world: {setting}")
    factions = _format_collection(payload.get("factions"), separator="; ", limit=12)
    if factions:
        parts.append(f"Factions you can reference: {factions}")
    mechanism = payload.get("core_mechanism", {})
    if isinstance(mechanism, dict):
        src = mechanism.get("source", "")
        lim = mechanism.get("limitation", "")
        cost = mechanism.get("cost", "")
        rarity = mechanism.get("rarity", "")
        if any([src, lim, cost, rarity]):
            parts.append(f"Power system: source={src}, limitation={lim}, cost={cost}, rarity={rarity}")
    for key, label in _WORLD_FIELDS:
        _append_field(parts, label, payload.get(key))
    topology = payload.get("spatial_topology")
    if isinstance(topology, dict):
        _append_field(parts, "Travel times", _format_distances(topology.get("distance_matrix")))
        _append_field(parts, "When rivals meet", topology.get("collision_detection_rules"))
    return " | ".join(parts) if parts else str(payload)


_WORLD_FIELDS = (
    ("geography_ecology", "Places"),
    ("active_locations", "Active locations"),
    ("society_power_structure", "Society"),
    ("historical_echoes", "History"),
    ("eras", "Eras"),
    ("magic_system_or_tech_level", "Magic or technology"),
    ("dynamic_ecology", "How the world responds"),
    ("threats", "Threats"),
)
_GENRE_FIELDS = (
    ("direction", "Author's direction"),
    ("pov", "Point of view"),
    ("tense", "Tense"),
    ("reader_promise", "What readers came for"),
    ("fresh_angle", "Fresh angle"),
    ("pacing_notes", "Pacing"),
    ("cliffhanger_types", "Chapter endings that suit this genre"),
    ("chapter_hook_template", "Chapter hook"),
)


def _append_field(parts: list[str], label: str, value: Any) -> None:
    if isinstance(value, dict):
        value = "; ".join(
            f"{key}: {_format_collection(item, separator='; ', limit=12)}" for key, item in value.items() if item
        )
    text = _format_collection(value, separator="; ", limit=12)
    if text:
        parts.append(f"{label}: {text}")


def _format_distances(matrix: Any) -> str:
    """Render ``A to B: 3 days (snow line)`` for each usable distance entry."""
    routes = []
    for entry in matrix if isinstance(matrix, list) else []:
        if not isinstance(entry, dict) or not (entry.get("from") and entry.get("to") and entry.get("travel_time")):
            continue
        shift = f" ({entry['climate_shift']})" if entry.get("climate_shift") else ""
        routes.append(f"{entry['from']} to {entry['to']}: {entry['travel_time']}{shift}")
    return "; ".join(routes)


def _format_genre_engine(payload: dict[str, Any]) -> str:
    parts = []
    genre = payload.get("genre", "")
    sub = payload.get("sub_genre", "")
    if genre:
        parts.append(f"Genre: {genre}" + (f" / {sub}" if sub else ""))
    tropes = _format_collection(payload.get("tropes"), separator=", ", limit=4)
    if tropes:
        parts.append(f"Key tropes to honor: {tropes}")
    tone = payload.get("tone", "")
    if tone:
        parts.append(f"Tone: {tone}")
    logline = payload.get("logline", "")
    if logline:
        parts.append(f"Logline: {logline}")
    for key, label in _GENRE_FIELDS:
        _append_field(parts, label, payload.get(key))
    return " | ".join(parts) if parts else str(payload)


# The author's idea may give away the twist: the novelist reads the critic's notes, and readers see the cover.
_NOT_TOLD_THE_IDEA = {"editor", "book-critic", "cover-designer"}


def _format_l2_slice(name: str, payload: dict[str, Any], agent_id: str = "") -> str:
    if name == "World_Codex":
        return f"    <{name}>{_format_world_codex(payload)}</{name}>"
    elif name == "Genre_Engine":
        if agent_id in _NOT_TOLD_THE_IDEA:
            payload = {key: value for key, value in payload.items() if key != "direction"}
        return f"    <{name}>{_format_genre_engine(payload)}</{name}>"
    else:
        return f"    <{name}>{payload}</{name}>"


_SLIM_LEVEL0_KEYS = ("chapter_id", "title", "summary_200", "unresolved_threads")


def slim_history(
    history: dict[str, Any],
    included_chapters: Collection[int],
) -> dict[str, Any]:
    """Return a copy of leveled L1 history trimmed for chapters shown verbatim in ``earlier_chapters``."""
    included = frozenset(included_chapters)
    if not included:
        return dict(history)
    slimmed = dict(history)
    level0 = history.get("level0_full")
    if isinstance(level0, list):
        slimmed["level0_full"] = [
            {key: entry[key] for key in _SLIM_LEVEL0_KEYS if key in entry}
            if isinstance(entry, dict) and extract_chapter_seq(entry.get("chapter_id")) in included
            else entry
            for entry in level0
        ]
    level1 = history.get("level1_summaries")
    if isinstance(level1, list):
        slimmed["level1_summaries"] = [
            {key: val for key, val in entry.items() if key != "claims"}
            if isinstance(entry, dict) and extract_chapter_seq(entry.get("chapter_id")) in included
            else entry
            for entry in level1
        ]
    return slimmed


def assemble_context(
    agent_id: str,
    l2_store: L2Store,
    l1_buffer: L1Buffer | None,
    l3_builder: L3Builder | None,
    task_input: dict[str, Any],
    system_instruction: str,
    *,
    earlier_chapters: EarlierText = EarlierText(),
) -> str:
    l1_compressor = L1Compressor(l1_buffer.project_id) if l1_buffer else None
    is_l3builder = isinstance(l3_builder, L3Builder)
    selector = L0Selector(l2_store, l1_compressor, l3_builder) if l1_compressor and is_l3builder else None

    l1_sections = ""
    l2_sections = ""
    l3_sections = ""

    if selector:
        ws = selector.get_working_set(agent_id, task_input)

        l1 = slim_history(ws.get("l1_history") or {}, earlier_chapters.chapters)
        if agent_id in {"editor", "beta-reader"} and l1_buffer is not None:
            try:
                recent_prose = l1_buffer.get_recent_prose(limit=1)
            except (OSError, ValueError):
                recent_prose = []
            if recent_prose:
                l1["recent_prose"] = recent_prose
        l1_parts = []
        for key, val in l1.items():
            l1_parts.append(f"    <{key}>{val}</{key}>")
        l1_sections = "\n".join(l1_parts)

        slices = ws.get("l2_slices", {})
        l2_parts = []
        for name, payload in slices.items():
            l2_parts.append(_format_l2_slice(name, payload, agent_id))
        l2_sections = "\n".join(l2_parts)

        injections = ws.get("l3_injections", [])
        if injections:
            l3_parts = []
            for doc in injections:
                part = doc.get("partition", "unknown")
                cid = doc.get("chapter_id", "")
                text = doc.get("text", "")
                l3_parts.append(f'    <doc partition="{part}" chapter_id="{cid}">{text}</doc>')
            l3_sections = "\n".join(l3_parts)
    else:
        l1_sections = _legacy_l1(agent_id, l1_buffer)
        l2_sections = _legacy_l2(agent_id, l2_store)
        l3_sections = _legacy_l3(agent_id, l1_buffer, task_input)

    earlier_block = f"\n  <earlier_chapters>\n{earlier_chapters.text}\n  </earlier_chapters>" if earlier_chapters else ""
    xml = f"""<context_assembly>
  <system_instruction>
{system_instruction}
  </system_instruction>{earlier_block}
  <active_protocols>
{l2_sections}
  </active_protocols>
  <recent_history>
{l1_sections}
  </recent_history>
  <rag_injections>
{l3_sections}
  </rag_injections>
  <current_task>
{json.dumps(task_input, ensure_ascii=False, sort_keys=True, default=str)}
  </current_task>
</context_assembly>"""
    return xml


_AGENT_HINTS = {
    "editor": "prose",
    "dialog-specialist": "dialog",
    "book-critic": "theme",
    "beta-reader": "prose",
    "plot-architect": "plot",
    "narrative-designer": "plot",
    "character-psychologist": "character",
    "cover-designer": "visual",
    "genre-specialist": "genre",
    "world-builder": "world",
    "narrative-designer-init": "plot",
    "character-psychologist-init": "character",
}


def _legacy_l2(agent_id: str, l2_store: L2Store) -> str:
    mapping = {
        "plot-architect": ["World_Codex", "Genre_Engine", "Psycho_Matrix", "Story_Graph", "Thematic_Anchor", "QA_Thresholds", "POV_Registry"],
        "narrative-designer": ["Story_Graph", "Thematic_Anchor", "QA_Thresholds", "POV_Registry", "Timeline_Engine"],
        "character-psychologist": ["Psycho_Matrix", "Voice_Fingerprints"],
        "dialog-specialist": ["Voice_Fingerprints", "Psycho_Matrix"],
        "editor": ["Prose_Style_Guide", "Voice_Fingerprints", "Visual_DNA", "World_Codex", "Genre_Engine"],
        "beta-reader": ["World_Codex", "Psycho_Matrix", "Story_Graph", "Thematic_Anchor", "QA_Thresholds", "POV_Registry", "Timeline_Engine"],
        "book-critic": ["Thematic_Anchor", "Genre_Engine"],
        "cover-designer": ["Genre_Engine", "World_Codex", "Psycho_Matrix", "Visual_DNA"],
    }
    modules = mapping.get(agent_id, ["World_Codex"])
    parts = []
    for mod in modules:
        payload = l2_store.read_payload(mod)
        parts.append(_format_l2_slice(mod, payload, agent_id))
    return "\n".join(parts)


def _legacy_l1(agent_id: str, l1_buffer: L1Buffer | None) -> str:
    if l1_buffer is None:
        return ""
    parts: list[str] = []
    if agent_id in {
        "plot-architect", "narrative-designer", "character-psychologist",
        "dialog-specialist", "beta-reader", "book-critic", "editor",
    }:
        beats = l1_buffer.get_recent_beat_sheets(limit=3)
        parts.append(f"    <recent_beats>{beats}</recent_beats>")
    if agent_id in {"character-psychologist", "dialog-specialist", "beta-reader", "editor"}:
        events = l1_buffer.get_recent_events(limit=5)
        parts.append(f"    <recent_events>{events}</recent_events>")
    if agent_id in {"beta-reader", "book-critic", "editor"}:
        prose = l1_buffer.get_recent_prose(limit=2)
        parts.append(f"    <recent_prose>{prose}</recent_prose>")
    return "\n".join(parts)


def _legacy_l3(agent_id: str, l1_buffer: L1Buffer | None, task_input: dict[str, Any]) -> str:
    if l1_buffer is None:
        return ""
    try:
        from ai_novel.memory.l3_index import L3Index
    except ImportError:
        return ""

    hint = _AGENT_HINTS.get(agent_id, "")
    terms: list[str] = [hint]

    def _flatten(v: Any) -> list[str]:
        if isinstance(v, str):
            return [v]
        if isinstance(v, (int, float)):
            return [str(v)]
        if isinstance(v, list):
            out: list[str] = []
            for item in v:
                out.extend(_flatten(item))
            return out
        if isinstance(v, dict):
            out: list[str] = []
            for val in v.values():
                out.extend(_flatten(val))
            return out
        return []

    terms.extend(_flatten(task_input))
    query = " ".join(terms).strip()

    l3_index = L3Index(l1_buffer.project_id)
    prose_results = l3_index.search("prose_archive", query, top_k=3)
    dialog_results = l3_index.search("dialog_archive", query, top_k=3)
    seen_ids: set[str] = set()
    docs: list[dict[str, Any]] = []
    for doc in prose_results + dialog_results:
        doc_id = doc.get("doc_id")
        if doc_id and doc_id not in seen_ids:
            seen_ids.add(doc_id)
            docs.append(doc)
        if len(docs) >= 3:
            break
    if not docs:
        return ""
    parts = []
    for doc in docs:
        partition = doc.get("partition", "unknown")
        doc_id = doc.get("doc_id", "")
        text = doc.get("text", "")
        parts.append(f'    <doc partition="{partition}" doc_id="{doc_id}">{text}</doc>')
    return "\n".join(parts)
