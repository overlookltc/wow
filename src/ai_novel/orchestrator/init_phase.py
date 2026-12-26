"""Project initialization phase running LLM calls in an in-memory staging L2 view.

None of the four serial LLM calls run inside a PostgreSQL transaction. Once all
13 L2 modules are derived and validated in memory, ``persist()`` writes the
``projects`` row, all 13 ``l2_documents`` rows, and the initial ``l1_buffers``
row atomically inside a single short ``PGPool.transaction()``.
"""
from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from typing import Any, Sequence

import psycopg

from ai_novel.agents.prompts import get_prompt
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.lie_ledger import plan_lies
from ai_novel.memory.l2_store import L2Store, _DEFAULT_MODULE_SPECS
from ai_novel.models import AMSDocument, EnhancedDirection, ProjectManifest
from ai_novel.utils import extract_json, is_placeholder, validate_path_segment

logger = logging.getLogger(__name__)

LLMType = Any


class InitPhaseError(RuntimeError):
    """A core init step produced unusable output; the project must not be created."""


class ProjectAlreadyExists(Exception):
    """Raised when init is asked to rebuild a project that already exists."""

    def __init__(self, project_id: str):
        self.project_id = project_id
        super().__init__(f"Project '{project_id}' already exists. Refusing to reinitialize. "
                         "To start another book, name its ID with --id.")


class _StagingL2Store(L2Store):
    """In-memory L2Store view used during init before anything is persisted to PG."""

    def __init__(self, project_id: str):
        super().__init__(project_id)
        self._docs: dict[str, AMSDocument] = {}

    def write(
        self,
        doc: AMSDocument,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(doc, AMSDocument):
            raise TypeError(f"Expected AMSDocument, got {type(doc).__name__}")
        module_name = validate_path_segment(doc.module_name, field_name="module_name")
        self._docs[module_name] = doc.model_copy(deep=True)

    def read(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> AMSDocument | None:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        doc = self._docs.get(safe_module)
        return doc.model_copy(deep=True) if doc is not None else None

    def read_payload(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        doc = self.read(module_name)
        return copy.deepcopy(doc.payload) if doc is not None else {}

    def read_all(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, AMSDocument]:
        return {k: v.model_copy(deep=True) for k, v in sorted(self._docs.items())}

    def delete(
        self,
        module_name: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        return self._docs.pop(safe_module, None) is not None

    def clear(self, conn: psycopg.Connection[Any] | None = None) -> int:
        count = len(self._docs)
        self._docs.clear()
        return count

    def list_modules(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[str]:
        return sorted(self._docs.keys())

    def init_defaults(
        self,
        _project_id: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        for agent_id, module_name in _DEFAULT_MODULE_SPECS:
            self.write(
                AMSDocument(
                    agent_id=agent_id,
                    module_name=module_name,
                    module_type="L2_GLOBAL_STATE",
                    update_timestamp=now,
                    updated_by="system",
                    payload={},
                )
            )


def _format_enhanced_preferences(direction: EnhancedDirection) -> str:
    """Render every non-empty EnhancedDirection field for the proposal."""
    rows: list[str] = []

    def add(label: str, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return
        elif isinstance(value, (list, dict)):
            if not value:
                return
            value = json.dumps(value, ensure_ascii=False, indent=2)
        rows.append(f"- {label}: {value}")

    add("Story idea", direction.story_seed)
    add("Genre", direction.genre)
    add("Sub-genre", direction.sub_genre)
    add("Tone", direction.tone)
    add("POV", direction.pov)
    add("Structure", direction.structure_mode)
    add("Setting", direction.setting_type)
    add("Technology or magic", direction.tech_level)
    add("Atmosphere", direction.atmosphere)
    add("Main locations", direction.location_hints)
    add("Volumes", direction.volume_count)
    add("Chapters per volume", direction.chapters_per_volume)
    add("Ending", direction.ending_type)
    add("Protagonist", direction.protagonist_concept)
    add("Protagonist's flaw", direction.protagonist_flaw)
    add("Antagonist", direction.antagonist_concept)
    add("Supporting characters", direction.supporting_count)
    add("Core relationship", direction.core_relationship)
    add("Suggested roles", direction.character_suggestions)

    if not rows:
        return ""
    return "\n\n## Preferences\n" + "\n".join(rows)


def _parse_core_output(raw: str, step: str) -> dict[str, Any]:
    """Parse a core init step's JSON. Unparseable output aborts initialization
    instead of silently creating a project built on empty defaults."""
    data = extract_json(raw or "")
    if not isinstance(data, dict):
        logger.error("%s output unparseable during init (first 200 chars): %r", step, (raw or "")[:200])
        raise InitPhaseError(f"{step} did not return a JSON object; project initialization was aborted")
    return data


class InitPhaseRunner:
    """Stages all init LLM calls and L2 derivation in memory, then persists atomically."""

    def __init__(self, project_id: str, llm: LLMType):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self.llm = llm
        self.l2: L2Store = _StagingL2Store(self.project_id)

    def _write_l2_payload(self, module_name: str, payload: dict[str, Any]) -> None:
        doc = self.l2.read(module_name)
        if doc:
            doc.payload = payload
            doc.updated_by = "init-phase"
            self.l2.write(doc)

    def _invoke_llm(self, ctx: str) -> str:
        # Support both callable and object with .invoke()
        if callable(self.llm) and not hasattr(self.llm, "invoke"):
            return str(self.llm(ctx))
        return str(self.llm.invoke(ctx))

    def _init_task_input(self, agent_id: str, direction: str | EnhancedDirection) -> tuple[str, dict[str, Any]]:
        if isinstance(direction, EnhancedDirection):
            return direction.to_direction_string(), dict(direction.to_enriched_task_input(agent_id))
        return direction, {"direction": direction}

    def run_genre_specialist(self, direction: str | EnhancedDirection) -> dict[str, Any]:
        direction_str, task_input = self._init_task_input("genre-specialist", direction)
        ctx = assemble_context(
            "genre-specialist",
            self.l2,
            None,
            None,
            task_input=task_input,
            system_instruction=get_prompt("genre-specialist"),
        )
        raw = self._invoke_llm(ctx)
        logger.debug("genre-specialist raw output (first 200 chars): %s", raw[:200])
        data = _parse_core_output(raw, "genre-specialist")
        data["direction"] = direction_str
        self._write_l2_payload("Genre_Engine", data)
        return data

    def run_world_builder(
        self, direction: str | EnhancedDirection, genre_engine: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        _, task_input = self._init_task_input("world-builder", direction)
        task_input["genre_engine"] = genre_engine
        ctx = assemble_context(
            "world-builder",
            self.l2,
            None,
            None,
            task_input=task_input,
            system_instruction=get_prompt("world-builder"),
        )
        raw = self._invoke_llm(ctx)
        logger.debug("world-builder raw (first 300 chars): %s", raw[:300])
        data = _parse_core_output(raw, "world-builder")
        hidden_truths = _usable_hidden_truths(data.pop("hidden_truths", None))

        # Ensure required fields have the expected JSON types even on explicit nulls.
        _ensure_type(data, "setting", str, "")
        _ensure_type(data, "geography_ecology", str, "")
        _ensure_type(data, "core_mechanism", dict, {})
        _ensure_type(data, "society_power_structure", str, "")
        _ensure_type(data, "historical_echoes", str, "")
        _ensure_type(data, "spatial_topology", dict, {})
        _ensure_type(data, "dynamic_ecology", dict, {})
        _ensure_type(data, "eras", list, [])
        _ensure_type(data, "factions", list, [])
        _ensure_type(data, "magic_system_or_tech_level", str, "")
        _ensure_type(data, "threats", list, [])
        _ensure_type(data, "active_locations", list, [])

        self._write_l2_payload("World_Codex", data)
        return data, hidden_truths

    def run_narrative_designer(
        self,
        direction: str | EnhancedDirection,
        world_codex: dict[str, Any],
        hidden_truths: Sequence[str] = (),
    ) -> dict[str, Any]:
        _, task_input = self._init_task_input("narrative-designer-init", direction)
        task_input["world_codex"] = world_codex
        if hidden_truths:
            task_input["hidden_truths"] = list(hidden_truths)
        ctx = assemble_context(
            "narrative-designer-init",
            self.l2,
            None,
            None,
            task_input=task_input,
            system_instruction=get_prompt("narrative-designer-init"),
        )
        raw = self._invoke_llm(ctx)
        logger.debug("narrative-designer-init raw output (first 200 chars): %s", raw[:200])
        data = _parse_core_output(raw, "narrative-designer-init")
        _ensure_type(data, "themes", list, [])
        _ensure_type(data, "volume_structure", list, [])
        _ensure_type(data, "seeds", list, [])
        data["lie_ledger"] = plan_lies(data.pop("lies", None), data["volume_structure"])
        data["cast_notes"] = _public_cast_notes(data.get("cast_notes"), data["lie_ledger"])
        self._write_l2_payload("Story_Graph", data)
        return data

    def run_character_psychologist(
        self,
        direction: str | EnhancedDirection,
        story_graph: dict[str, Any],
        world_codex: dict[str, Any],
        genre_engine: dict[str, Any],
    ) -> dict[str, Any]:
        """Create the cast from what everyone knows. The novelist reads the profiles, and the plan and the idea hold secrets."""
        _, task_input = self._init_task_input("character-psychologist-init", direction)
        del task_input["direction"]
        task_input.update({
            "cast_notes": story_graph["cast_notes"],
            "themes": story_graph["themes"],
            "world_codex": world_codex,
            "genre_engine": {key: value for key, value in genre_engine.items() if key != "direction"},
        })
        ctx = assemble_context(
            "character-psychologist-init",
            self.l2,
            None,
            None,
            task_input=task_input,
            system_instruction=get_prompt("character-psychologist-init"),
        )
        raw = self._invoke_llm(ctx)
        logger.debug("character-psychologist-init raw (first 300 chars): %s", raw[:300])
        data = _parse_core_output(raw, "character-psychologist-init")

        _ensure_type(data, "protagonist", dict, {})
        _ensure_type(data, "supporting", list, [])
        data["supporting"] = [c for c in data["supporting"] if isinstance(c, dict)]
        _ensure_type(data, "relationship_web", str, "")

        self._write_l2_payload("Psycho_Matrix", data)
        return data

    def _init_character_graph(self, psycho: dict[str, Any]) -> None:
        from ai_novel.memory.character_graph import CharacterGraph

        cg = CharacterGraph()
        protagonist = psycho.get("protagonist") if isinstance(psycho.get("protagonist"), dict) else {}
        supporting = psycho.get("supporting") if isinstance(psycho.get("supporting"), list) else []

        node_ids: list[str] = []
        if protagonist and protagonist.get("name"):
            cg.get_or_create_node(
                "PROTAG",
                name=protagonist.get("name", "Protagonist"),
                char_type="protagonist",
                tier="S",
            )
            node_ids.append("PROTAG")
        for i, char in enumerate(supporting):
            if isinstance(char, dict) and char.get("name"):
                cid = f"CHAR_{chr(65 + i)}"
                tier = "A" if i < 2 else "B"
                cg.get_or_create_node(cid, name=char.get("name", f"Character {i}"), char_type="supporting", tier=tier)
                node_ids.append(cid)

        if "PROTAG" in node_ids:
            for cid in node_ids:
                if cid != "PROTAG":
                    cg.add_edge(from_id="PROTAG", to_id=cid, relation_type="ally", direction="friendly")
        for i, a in enumerate(node_ids):
            for b in node_ids[i + 1:]:
                if a != "PROTAG" and b != "PROTAG":
                    cg.add_edge(from_id=a, to_id=b, relation_type="ally", direction="friendly")

        cg.update_metrics()
        self._write_l2_payload("Character_Graph", cg.to_payload())

    def generate_proposal(
        self,
        direction: str,
        preferences: EnhancedDirection | None = None,
    ) -> str:
        """Render the proposal markdown string from staged L2 modules (no disk writes)."""
        genre = self.l2.read_payload("Genre_Engine")
        world = self.l2.read_payload("World_Codex")
        story = self.l2.read_payload("Story_Graph")
        psycho = self.l2.read_payload("Psycho_Matrix")

        raw_titles = genre.get("title_candidates")
        title_candidates = [
            item.strip()
            for item in raw_titles
            if isinstance(item, str) and item.strip()
        ] if isinstance(raw_titles, (list, tuple)) else []
        while len(title_candidates) < 3:
            title_candidates.append("TBD")

        volume_structure = story.get("volume_structure")
        if not isinstance(volume_structure, (list, tuple)):
            volume_structure = []
        first_volume = next(
            (item for item in volume_structure if isinstance(item, dict)),
            {"chapters": 10, "summary": "TBD"},
        )

        preferences_block = _format_enhanced_preferences(preferences) if preferences else ""
        protagonist_card = psycho.get("protagonist") if isinstance(psycho.get("protagonist"), dict) else {}
        return f"""# Story Proposal

## Direction
{direction}{preferences_block}

## Title Candidates
- {title_candidates[0]}
- {title_candidates[1]}
- {title_candidates[2]}

## Logline
{genre.get('logline', 'TBD')}

## World
{json.dumps(world, ensure_ascii=False, indent=2)}

## Protagonist
{json.dumps(protagonist_card, ensure_ascii=False, indent=2)}

## Volume 1 Outline ({first_volume.get('chapters', 10)} chapters)
{first_volume.get('summary', 'TBD')}

## Style
- POV: {genre.get('pov', 'third person limited')}
- Tense: {genre.get('tense', 'past')}
- Tone: {genre.get('tone', 'TBD')}

---
**Status**: awaiting confirmation
"""

    def run(self, direction: str | EnhancedDirection) -> str:
        """Execute all 4 LLM steps and derive all 13 L2 modules in memory."""
        preferences = direction if isinstance(direction, EnhancedDirection) else None
        direction_str = direction.to_direction_string() if isinstance(direction, EnhancedDirection) else direction
        self.l2.init_defaults(self.project_id)
        genre = self.run_genre_specialist(direction)
        world, hidden_truths = self.run_world_builder(direction, genre)
        story = self.run_narrative_designer(direction, world, hidden_truths=hidden_truths)
        psycho = self.run_character_psychologist(direction, story, world, genre)

        self._init_voice_fingerprints(psycho)
        self._init_prose_style_guide(genre)
        self._init_visual_dna(genre, world)
        self._init_thematic_anchor(story)
        self._init_character_graph(psycho)
        self._init_timeline_engine(story)
        self._init_pov_registry()
        self._init_seed_pool(story)
        self._init_qa_thresholds()
        self._init_tension_architecture()

        if preferences is not None:
            return self.generate_proposal(direction_str, preferences=preferences)
        return self.generate_proposal(direction_str)

    def persist(
        self,
        manifest: ProjectManifest,
        *,
        conn: psycopg.Connection[Any] | None = None,
    ) -> ProjectManifest:
        """Atomically persist project metadata, all 13 staged L2 modules, and initial L1 buffer."""
        from ai_novel.db.pg_pool import PGPool
        from ai_novel.db.project_repo import ProjectRepository

        if manifest.project_id != self.project_id:
            raise ValueError(
                f"Manifest project_id {manifest.project_id!r} does not match runner project_id {self.project_id!r}"
            )

        staged_docs = self.l2.read_all()
        expected_modules = {name for _, name in _DEFAULT_MODULE_SPECS}
        missing = sorted(expected_modules - set(staged_docs.keys()))
        if missing:
            raise InitPhaseError(
                f"Staged L2 state is incomplete for '{self.project_id}'; missing modules: {', '.join(missing)}"
            )

        def _do_persist(c: psycopg.Connection[Any]) -> ProjectManifest:
            project_repo = ProjectRepository()
            try:
                created = project_repo.create(manifest, conn=c)
            except psycopg.errors.UniqueViolation as exc:
                raise ProjectAlreadyExists(self.project_id) from exc

            real_l2 = L2Store(self.project_id)
            for module_name in sorted(staged_docs):
                real_l2.write(staged_docs[module_name], conn=c)

            c.execute(
                """
                INSERT INTO l1_buffers (project_id)
                VALUES (%s)
                ON CONFLICT (project_id) DO NOTHING
                """,
                (self.project_id,),
            )
            return created

        if conn is not None:
            return _do_persist(conn)
        with PGPool.transaction() as c:
            return _do_persist(c)

    def _init_voice_fingerprints(self, psycho: dict[str, Any]) -> None:
        fingerprints = {}
        protagonist = psycho.get("protagonist") if isinstance(psycho.get("protagonist"), dict) else {}
        if protagonist and "linguistic_fingerprint" in protagonist:
            fingerprints[protagonist.get("name", "protagonist")] = protagonist["linguistic_fingerprint"]
        supporting = psycho.get("supporting") if isinstance(psycho.get("supporting"), list) else []
        for char in supporting:
            if isinstance(char, dict) and "linguistic_fingerprint" in char:
                fingerprints[char.get("name", "unknown")] = char["linguistic_fingerprint"]
        self._write_l2_payload("Voice_Fingerprints", {"fingerprints": fingerprints, "updates": []})

    def _init_prose_style_guide(self, genre: dict[str, Any]) -> None:
        payload = {
            "tone": genre.get("tone", ""),
            "pov": genre.get("pov", "third"),
            "tense": genre.get("tense", "past"),
            "sentence_rhythm": "default",
            "dialog_density": "medium",
        }
        self._write_l2_payload("Prose_Style_Guide", payload)

    def _init_visual_dna(self, genre: dict[str, Any], world: dict[str, Any]) -> None:
        tone = genre.get("tone") if isinstance(genre.get("tone"), str) else ""
        setting = world.get("setting") if isinstance(world.get("setting"), str) else ""
        payload = {
            "art_style": f"{genre.get('genre', '')} - {genre.get('sub_genre', '')}",
            "color_palette": _derive_color_palette(tone, setting),
            "lighting_mood": tone if tone else "",
            "compositional_rules": "rule of thirds, leading lines, foreground elements, dynamic diagonals",
        }
        self._write_l2_payload("Visual_DNA", payload)

    def _init_thematic_anchor(self, story: dict[str, Any]) -> None:
        themes = story.get("themes")
        payload = {
            "themes": themes if isinstance(themes, list) else [],
            "golden_lines_archive": [],
            "last_re_anchor": "",
        }
        self._write_l2_payload("Thematic_Anchor", payload)

    def _init_timeline_engine(self, _story: dict[str, Any]) -> None:
        world = self.l2.read_payload("World_Codex")
        eras = world.get("eras") if isinstance(world.get("eras"), list) else []
        eras = [era for era in eras if isinstance(era, str) and era]
        current_era = eras[0] if eras else ""
        self._write_l2_payload("Timeline_Engine", {
            "calendar": {
                "era_name": current_era,
                "current_date": f"{current_era}, Year 1" if current_era else "",
                "epoch_start": "CH_001",
                "elapsed_absolute": "0 years",
            },
            "events": [],
            "time_jumps": [],
            "flashback_registry": [],
        })

    def _init_pov_registry(self) -> None:
        self._write_l2_payload("POV_Registry", {
            "pov_characters": [{"char_id": "PROTAG", "introduced_pov": "CH_001", "narrative_voice": {"distance": "close", "tense": "present_within_past"}, "knowledge_model": {"known_events": [], "unknown_events": [], "misconceptions": []}, "timeline_deviation": 0}],
            "chapter_assignments": [],
            "balance_rules": {"protagonist_min_ratio": 0.25, "max_consecutive_non_protag": 8, "max_active_povs": 12, "per_char_max_consecutive": 4, "new_pov_cooldown": 5},
            "cross_pov_consistency": [],
        })

    def _init_tension_architecture(self) -> None:
        from ai_novel.memory.tension_tracker import _DEFAULT_PAYLOAD

        self._write_l2_payload("Tension_Architecture", copy.deepcopy(_DEFAULT_PAYLOAD))

    def _init_seed_pool(self, story: dict[str, Any]) -> None:
        sg_doc = self.l2.read("Story_Graph")
        if sg_doc:
            _ensure_type(sg_doc.payload, "seed_pool", dict, {})
            seed_pool = sg_doc.payload["seed_pool"]
            _ensure_type(seed_pool, "seeds", list, [])
            _ensure_type(seed_pool, "sub_lines", list, [])
            _ensure_type(seed_pool, "health", dict, {})
            _ensure_type(seed_pool, "convergence_protocol", dict, {})
            _ensure_type(sg_doc.payload, "active_seeds", list, [])

            legacy_seeds = sg_doc.payload.get("seeds")
            if not isinstance(legacy_seeds, list):
                legacy_seeds = []
            if legacy_seeds and not seed_pool["seeds"]:
                from ai_novel.models import Seed
                for i, seed_title in enumerate(legacy_seeds):
                    seed = Seed(
                        seed_id=f"SED_{i + 1:03d}",
                        title=str(seed_title)[:80],
                        content=str(seed_title),
                        type="main",
                        priority="B",
                    )
                    seed_pool["seeds"].append(seed.model_dump())
                    sg_doc.payload["active_seeds"].append(str(seed_title))

            from ai_novel.memory.seed_manager import build_volume_gates
            conv = seed_pool["convergence_protocol"]
            if not isinstance(conv.get("per_volume_gates"), list) or not conv["per_volume_gates"]:
                volume_structure = story.get("volume_structure") if isinstance(story, dict) else None
                conv["per_volume_gates"] = build_volume_gates(volume_structure)

            self.l2.write(sg_doc)

    def _init_qa_thresholds(self) -> None:
        self._write_l2_payload("QA_Thresholds", {
            "logic_consistency_min": 7,
            "plot_progression_min": 7,
            "pacing_hook_min": 6,
            "information_density_min": 6,
            "thematic_alignment_min": 6,
        })


_CAST_NOTE_FIELDS = ("name", "age", "public_role", "ties")


def _public_cast_notes(raw: Any, lie_ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The planner's notes on the cast, limited to the public fields, with every liar in the list."""
    notes: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        note = {key: item[key] for key in _CAST_NOTE_FIELDS if _usable_note(item.get(key))}
        if isinstance(note.get("name"), str):
            notes.append(note)
    if not notes:
        logger.warning("the story plan has no usable cast notes; the cast is created without them")
    known = {note["name"].strip().casefold() for note in notes}
    for lie in lie_ledger:
        speaker = lie["speaker"]
        if speaker.casefold() not in known:
            known.add(speaker.casefold())
            notes.append({"name": speaker})
    return notes


def _usable_hidden_truths(raw: Any) -> list[str]:
    items = [raw] if isinstance(raw, str) else raw if isinstance(raw, (list, tuple)) else []
    return [item.strip() for item in items if isinstance(item, str) and item.strip() and not is_placeholder(item)]


def _usable_note(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip()) and not is_placeholder(value)
    return isinstance(value, (int, float, list, dict)) and bool(value) and value is not True


def _ensure_type(mapping: dict[str, Any], key: str, expected: type, fallback: Any) -> None:
    value = mapping.get(key)
    if not isinstance(value, expected):
        mapping[key] = fallback


def _derive_color_palette(tone: str, setting: str) -> str:
    tone = tone if isinstance(tone, str) else ""
    setting = setting if isinstance(setting, str) else ""
    combined = (tone + " " + setting).lower()
    if any(w in combined for w in ("grim", "dark", "noir")):
        return "dark earth tones: graphite, rust red, deep black, alley blue, with ash-silver and amber highlights"
    if any(w in combined for w in ("mystery", "suspense", "detective")):
        return "cool city tones: slate blue, concrete gray, rain-night black, neon violet, with cold white and dark red highlights"
    if any(w in combined for w in ("epic", "fantasy")):
        return "warm epic tones: old gold, deep brown, forest green, slate, with silver and pale gold highlights"
    if any(w in combined for w in ("warm", "hopeful")):
        return "soft warm tones: amber, pale moss, cream, soft taupe, with honey and light blue highlights"
    return "muted neutral tones: slate, dark green, earth brown, with ivory and silver-gray highlights"
