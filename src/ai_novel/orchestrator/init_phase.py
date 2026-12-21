import json
import logging
from pathlib import Path
from typing import Any

from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.agents.prompts import get_prompt
from ai_novel.models import EnhancedDirection
from ai_novel.utils import extract_json

logger = logging.getLogger(__name__)

LLMType = Any


class InitPhaseError(RuntimeError):
    """A core init step produced unusable output; the project must not be created."""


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

    add("故事核心", direction.story_seed)
    add("一级类型", direction.genre)
    add("子类型", direction.sub_genre)
    add("基调", direction.tone)
    add("POV", direction.pov)
    add("叙事结构", direction.structure_mode)
    add("世界类型", direction.setting_type)
    add("科技/魔法水平", direction.tech_level)
    add("氛围", direction.atmosphere)
    add("核心场景", direction.location_hints)
    add("计划卷数", direction.volume_count)
    add("每卷章数", direction.chapters_per_volume)
    add("结局类型", direction.ending_type)
    add("主角概念", direction.protagonist_concept)
    add("主角核心缺陷", direction.protagonist_flaw)
    add("对手/反派概念", direction.antagonist_concept)
    add("核心配角数量", direction.supporting_count)
    add("核心关系类型", direction.core_relationship)
    add("角色建议", direction.character_suggestions)

    if not rows:
        return ""
    return "\n\n## 创作偏好\n" + "\n".join(rows)


def _parse_core_output(raw: str, step: str) -> dict[str, Any]:
    """Parse a core init step's JSON. Unparseable output aborts initialization
    instead of silently creating a project built on empty defaults."""
    data = extract_json(raw or "")
    if not isinstance(data, dict):
        logger.error("%s output unparseable during init (first 200 chars): %r", step, (raw or "")[:200])
        raise InitPhaseError(f"{step} 输出无法解析为 JSON 对象，项目初始化已中止")
    return data


class InitPhaseRunner:
    def __init__(self, project_dir: Path, llm: LLMType):
        self.project_dir = project_dir
        self.llm = llm
        self.l2 = L2Store(project_dir)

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

    def run_world_builder(self, direction: str | EnhancedDirection, genre_engine: dict[str, Any]) -> dict[str, Any]:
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
        return data

    def run_narrative_designer(self, direction: str | EnhancedDirection, world_codex: dict[str, Any]) -> dict[str, Any]:
        _, task_input = self._init_task_input("narrative-designer-init", direction)
        task_input["world_codex"] = world_codex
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
        self._write_l2_payload("Story_Graph", data)
        return data

    def run_character_psychologist(
        self,
        direction: str | EnhancedDirection,
        story_graph: dict[str, Any],
        world_codex: dict[str, Any],
        genre_engine: dict[str, Any],
    ) -> dict[str, Any]:
        _, task_input = self._init_task_input("character-psychologist-init", direction)
        task_input.update({
            "story_graph": story_graph,
            "world_codex": world_codex,
            "genre_engine": genre_engine,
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

        # Build name → ID map and ID list
        node_ids: list[str] = []
        if protagonist and protagonist.get("name"):
            cg.get_or_create_node(
                "PROTAG",
                name=protagonist.get("name", "主角"),
                char_type="protagonist",
                tier="S",
            )
            node_ids.append("PROTAG")
        for i, char in enumerate(supporting):
            if isinstance(char, dict) and char.get("name"):
                cid = f"CHAR_{chr(65 + i)}"
                tier = "A" if i < 2 else "B"
                cg.get_or_create_node(cid, name=char.get("name", f"角色{i}"), char_type="supporting", tier=tier)
                node_ids.append(cid)

        # Directly create edges from node list — PROTAG ↔ every supporting, supporting ↔ supporting
        if "PROTAG" in node_ids:
            for cid in node_ids:
                if cid != "PROTAG":
                    cg.add_edge(from_id="PROTAG", to_id=cid, relation_type="ally", direction="friendly")
        for i, a in enumerate(node_ids):
            for b in node_ids[i + 1:]:
                if a != "PROTAG" and b != "PROTAG":
                    cg.add_edge(from_id=a, to_id=b, relation_type="ally", direction="friendly")

        cg.update_metrics()
        payload = cg.to_payload()
        self._write_l2_payload("Character_Graph", payload)

    def generate_proposal(
        self,
        direction: str,
        preferences: EnhancedDirection | None = None,
    ) -> str:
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
            title_candidates.append("待定")

        volume_structure = story.get("volume_structure")
        if not isinstance(volume_structure, (list, tuple)):
            volume_structure = []
        first_volume = next(
            (item for item in volume_structure if isinstance(item, dict)),
            {"chapters": 10, "summary": "待定"},
        )

        preferences_block = _format_enhanced_preferences(preferences) if preferences else ""
        protagonist_card = psycho.get("protagonist") if isinstance(psycho.get("protagonist"), dict) else {}
        proposal = f"""# 《创作方案确认书》

## 创作方向
{direction}{preferences_block}

## 书名建议（3 个候选）
- {title_candidates[0]}
- {title_candidates[1]}
- {title_candidates[2]}

## 一句话卖点
{genre.get('logline', '待定')}

## 世界观核心设定
{json.dumps(world, ensure_ascii=False, indent=2)}

## 主角人设卡
{json.dumps(protagonist_card, ensure_ascii=False, indent=2)}

## 第一卷粗纲（{first_volume.get('chapters', 10)} 章）
{first_volume.get('summary', '待定')}

## 风格定位
- POV: {genre.get('pov', '第三人称')}
- 文学调性: {genre.get('tone', '待定')}

---
**状态**: 待确认 | 回复「确认」即可开工
"""
        path = self.project_dir / "project_proposal.md"
        path.write_text(proposal, encoding="utf-8")
        return str(path)

    def run(self, direction: str | EnhancedDirection) -> str:
        preferences = direction if isinstance(direction, EnhancedDirection) else None
        direction_str = direction.to_direction_string() if isinstance(direction, EnhancedDirection) else direction
        self.l2.init_defaults(self.project_dir.name)
        genre = self.run_genre_specialist(direction)
        world = self.run_world_builder(direction, genre)
        story = self.run_narrative_designer(direction, world)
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

        # Init Tension_Architecture (Phase 6)
        try:
            from ai_novel.memory.tension_tracker import TensionTracker
            TensionTracker(self.project_dir)
        except Exception:
            logger.warning("Tension_Architecture init failed", exc_info=True)

        if preferences is not None:
            return self.generate_proposal(direction_str, preferences=preferences)
        return self.generate_proposal(direction_str)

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
            "compositional_rules": "默认构图规则：三分法、引导线、前景元素、动态对角线",
        }
        self._write_l2_payload("Visual_DNA", payload)

    def _init_thematic_anchor(self, story: dict[str, Any]) -> None:
        themes = story.get("themes")
        payload = {
            "themes": themes if isinstance(themes, list) else [],
            "golden_lines_archive": [],
            "last_re_anchor指令": "",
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
                "current_date": f"{current_era} 元年" if current_era else "",
                "epoch_start": "CH_001",
                "elapsed_absolute": "0年",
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

            # Migrate old seeds[] to seed_pool.seeds[] as structured seeds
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

            # Per-volume convergence gates come from a fixed template, not the LLM.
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
            "reject_threshold": "any_dimension_below_7_or_Fatal_Error",
            "revise_threshold": "any_dimension_below_6_or_Warning",
            "max_revise_loops": 3,
            "circuit_breaker_max_rejects": 5,
        })


def _ensure_type(mapping: dict[str, Any], key: str, expected: type, fallback: Any) -> None:
    value = mapping.get(key)
    if not isinstance(value, expected):
        mapping[key] = fallback


def _derive_color_palette(tone: str, setting: str) -> str:
    tone = tone if isinstance(tone, str) else ""
    setting = setting if isinstance(setting, str) else ""
    combined = (tone + " " + setting).lower()
    if any(w in combined for w in ("grim", "dark", "noir", "悲壮", "暗黑", "黑暗", "沉重")):
        return "暗沉大地色系：石墨灰、锈铁红、深黑、暗巷蓝，高光点缀灰银与琥珀色"
    if any(w in combined for w in ("mystery", "suspense", "侦探", "悬疑", "推理")):
        return "冷调城市色系：深灰蓝、水泥灰、雨夜黑、霓虹紫，高光点缀玻璃冷白与血迹暗红"
    if any(w in combined for w in ("epic", "fantasy", "史诗", "奇幻", "魔幻")):
        return "史诗暖色系：暗金、深褐、森林绿、石板灰，高光点缀银白与淡金"
    if any(w in combined for w in ("warm", "hopeful", "温暖", "希望")):
        return "温暖柔和色系：琥珀金、浅苔藓绿、奶油白、柔灰棕，高光点缀蜜色与淡蓝"
    return "暗调中性色系：石板灰、墨绿、土褐色，高光点缀象牙白与银灰"
