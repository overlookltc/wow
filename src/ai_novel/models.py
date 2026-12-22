from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class AMSHeader(BaseModel):
    ams_version: str = "1.0"
    agent_id: str
    module_name: str
    module_type: Literal["L0_RUNTIME", "L1_EVENT_BUFFER", "L2_GLOBAL_STATE", "L3_RAG_COLD"]
    update_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_by: str
    data_freshness: Literal["high", "medium", "low"] = "high"
    downstream_dependencies: list[str] = Field(default_factory=list)
    upstream_dependencies: list[str] = Field(default_factory=list)


class AMSDocument(BaseModel):
    ams_version: str = "1.0"
    agent_id: str
    module_name: str
    module_type: str
    update_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_by: str
    data_freshness: str = "high"
    downstream_dependencies: list[str] = Field(default_factory=list)
    upstream_dependencies: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class ProjectManifest(BaseModel):
    project_id: str
    status: Literal["init", "serializing", "suspended", "completed"]
    title: str
    genre: str
    synopsis: str = ""
    tags: list[str] = Field(default_factory=list)
    season: str = "Season 1"
    update_schedule: str = "New chapters weekly"
    created_at: datetime
    confirmed_at: Optional[datetime] = None
    schedule: dict[str, Any] = Field(default_factory=lambda: {
        "frequency_hours": 24,
        "preferred_time_window": None,
        "max_chapters_per_day": 1,
    })
    progress: dict[str, Any] = Field(default_factory=dict)
    quality_gate: dict[str, Any] = Field(default_factory=dict)


class BeatSheet(BaseModel):
    chapter_id: str
    chapter_title: str = ""
    structural_role: str
    five_components: dict[str, str] = Field(default_factory=dict)
    tension_profile: dict[str, Any] = Field(default_factory=dict)
    atomic_beats: list[dict[str, Any]] = Field(default_factory=list)
    scene_id: str = ""
    narrative_function: str = ""
    key_beats: list[str] = Field(default_factory=list)
    subtext_instruction: str = ""
    mandatory_elements: list[str] = Field(default_factory=list)
    # Names, dates, numbers, and clues for the writer, who does not see the Story_Graph.
    exact_facts: list[str] = Field(default_factory=list)
    causal_chain_validation: str = ""
    new_revelations_count: int = 0
    character_assets_used: list[str] = Field(default_factory=list)
    state_deltas: dict[str, Any] = Field(default_factory=dict)
    estimated_word_count: int = 2000
    has_plot_choice: bool = False
    plot_choice_hint: str = ""
    plot_choice: dict[str, Any] = Field(default_factory=dict)
    published_at: Optional[datetime] = None

    @field_validator("tension_profile", mode="before")
    @classmethod
    def _normalize_tension_profile(cls, value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    @field_validator("exact_facts", mode="before")
    @classmethod
    def _normalize_exact_facts(cls, value: Any) -> list[str]:
        """Accept a string, a mapping, or a mixed list, so one odd item cannot void the beat sheet."""
        if isinstance(value, dict):
            value = [{key: item} for key, item in value.items()]
        elif isinstance(value, str):
            value = [value]
        facts = []
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict):
                item = "; ".join(f"{key}: {text}" for key, text in item.items() if text not in (None, ""))
            text = str(item).strip() if item is not None else ""
            if text and not (text.startswith("<") and text.endswith(">")):
                facts.append(text)
        return facts

    @field_validator("plot_choice", mode="before")
    @classmethod
    def _normalize_plot_choice(cls, value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    @classmethod
    def is_template_regurgitation(cls, data: dict[str, Any]) -> bool:
        """Detect LLM template regurgitation — placeholder values."""
        if not isinstance(data, dict):
            return False

        def is_placeholder(value: Any) -> bool:
            if not isinstance(value, str):
                return False
            stripped = value.strip()
            if stripped.lower() == "string":
                return True
            return len(stripped) >= 2 and stripped.startswith("<") and stripped.endswith(">")

        if is_placeholder(data.get("structural_role")):
            return True
        if is_placeholder(data.get("chapter_id")):
            return True
        beats = data.get("atomic_beats")
        if isinstance(beats, list) and len(beats) == 1 and isinstance(beats[0], dict):
            b = beats[0]
            if all(is_placeholder(b.get(k)) for k in ("beat_id", "action", "function")):
                return True
        return False


class KeyEvent(BaseModel):
    event_type: str
    characters_involved: list[str] = Field(default_factory=list)
    location: str = ""
    trigger_seed: str | None = None
    outcome: str = ""


class CharacterDelta(BaseModel):
    id: str
    stress_level: str | None = None
    moral_position: str | None = None
    arc_stage_progress: str | None = None
    location_change: str | None = None
    relationship_change: str | None = None


class LocationDelta(BaseModel):
    id: str
    status: str | None = None
    faction_control: str | None = None


class SeedDelta(BaseModel):
    id: str
    old_status: str = ""
    new_status: str = ""
    note: str = ""  # free-text description of the change, when the model gives one


class StateChanges(BaseModel):
    character_deltas: list[CharacterDelta] = Field(default_factory=list)
    location_deltas: list[LocationDelta] = Field(default_factory=list)
    seed_deltas: list[SeedDelta] = Field(default_factory=list)


class Claim(BaseModel):
    """Something a character said that the chapter does not show to be true."""
    speaker: str = ""
    claim: str


class ChapterSummary(BaseModel):
    chapter_id: str
    title: str = ""
    summary_200: str = ""
    key_events: list[KeyEvent] = Field(default_factory=list)
    state_changes: StateChanges = Field(default_factory=StateChanges)
    unresolved_threads: list[str] = Field(default_factory=list)
    new_elements: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)


class ArcData(BaseModel):
    current_phase: int = 1
    phase_name: str = "innocence"
    phase_definition: str = ""
    progress_percent: int = 0
    transition_triggers: dict[str, Any] = Field(default_factory=dict)
    arc_log: list[dict[str, Any]] = Field(default_factory=list)


class Lifecycle(BaseModel):
    status: str = "active"
    introduced_at: str = ""
    last_appearance: str = ""
    chapters_since_last: int = 0
    exit_chapter: str | None = None
    exit_reason: str | None = None
    dormancy_warning: bool = False


class CharacterNode(BaseModel):
    char_id: str
    name: str
    type: str = "supporting"
    lifecycle: Lifecycle = Field(default_factory=Lifecycle)
    tier: str = "B"
    tier_history: list[dict[str, Any]] = Field(default_factory=list)
    arc: ArcData = Field(default_factory=ArcData)
    state: dict[str, Any] = Field(default_factory=dict)
    location: dict[str, str] = Field(default_factory=dict)
    faction_id: str = ""
    faction_role: str = ""
    narrative_function: list[str] = Field(default_factory=list)
    pov_eligible: bool = False
    pov_style: str = ""


class RelationshipEdge(BaseModel):
    edge_id: str
    from_id: str
    to_id: str
    relation_type: str = "ally"
    intensity: float = 0.5
    direction: str = "neutral"
    sentiment: dict[str, float] = Field(default_factory=lambda: {"from_perspective": 0.0, "to_perspective": 0.0})
    since_chapter: str = ""
    last_affected: str = ""
    affecting_event: str = ""
    status: str = "active"
    resolution_hint: str = ""


class AppearanceLog(BaseModel):
    char_id: str
    chapter: str
    role_in_chapter: str = "supporting"
    key_action: str = ""
    state_snapshot: dict[str, Any] = Field(default_factory=dict)


class LineageData(BaseModel):
    lineage_id: str
    family_name: str
    curse_or_legacy: str = ""
    generations: list[dict[str, Any]] = Field(default_factory=list)
    inter_lineage_conflicts: list[dict[str, Any]] = Field(default_factory=list)


class CharacterGraphData(BaseModel):
    """Full Character_Graph.json payload."""
    nodes: list[CharacterNode] = Field(default_factory=list)
    edges: list[RelationshipEdge] = Field(default_factory=list)
    appearance_log: list[AppearanceLog] = Field(default_factory=list)
    state_changes: list[dict[str, Any]] = Field(default_factory=list)
    lineages: list[LineageData] = Field(default_factory=list)
    cross_references: dict[str, dict[str, Any]] = Field(default_factory=dict)
    global_metrics: dict[str, Any] = Field(default_factory=dict)


class Seed(BaseModel):
    seed_id: str
    title: str = ""
    content: str = ""
    planted_summary: str = ""
    type: str = "main"
    sub_line_id: str | None = None
    status: str = "planted"
    status_since: str = ""
    status_history: list[dict[str, Any]] = Field(default_factory=list)
    planted_at: str = ""
    planted_by: str = ""
    target_volume: int = 1
    target_chapter_range: list[int] = Field(default_factory=list)
    last_advanced: str = ""
    dormancy_counter: int = 0
    priority: str = "B"
    related_characters: list[str] = Field(default_factory=list)
    related_locations: list[str] = Field(default_factory=list)
    related_artifacts: list[str] = Field(default_factory=list)
    conflicts_with_seeds: list[str] = Field(default_factory=list)
    resolution_conditions: list[str] = Field(default_factory=list)
    resolution_chapter: str | None = None
    resolution_summary: str | None = None
    recovery: str | None = None


class LieSetup(BaseModel):
    """An everyday fact a reader has to know before a clue can mean anything to them."""
    chapter: int
    detail: str
    shown_in: int | None = None


class LieClue(BaseModel):
    chapter: int
    detail: str
    shown_in: int | None = None
    setup: LieSetup | None = None


class Lie(BaseModel):
    """A planned lie. The ``*_in`` fields hold the chapter where each step reached the page."""
    lie_id: str = ""
    speaker: str
    claim: str
    truth: str
    motive: str = ""
    tell_chapter: int
    clues: list[LieClue]
    expose_chapter: int
    reader_first: bool = False
    misreading: str = ""
    told_in: int | None = None
    exposed_in: int | None = None


class SubLine(BaseModel):
    sub_line_id: str
    name: str = ""
    description: str = ""
    seeds: list[str] = Field(default_factory=list)
    status: str = "dormant"
    first_planted: str = ""
    last_advanced: str = ""
    dormancy_limit: int = 15
    hint_cadence: int = 8
    hints_since_last: int = 0


class SeedHealth(BaseModel):
    total_seeds: int = 0
    resolved: int = 0
    active: int = 0
    dormant_beyond_limit: int = 0
    overdue: int = 0
    main_line_health: float = 1.0
    sub_line_coverage: float = 1.0
    resolution_rate: str = "0%"
    alerts: list[dict[str, Any]] = Field(default_factory=list)


class ConvergenceProtocol(BaseModel):
    final_convergence_volume: int = 3
    convergence_point_chapter_range: list[int] = Field(default_factory=lambda: [85, 95])
    hard_convergence_seeds: list[str] = Field(default_factory=list)
    soft_convergence_seeds: list[str] = Field(default_factory=list)
    per_volume_gates: list[dict[str, Any]] = Field(default_factory=list)


class SeedPool(BaseModel):
    seeds: list[Seed] = Field(default_factory=list)
    sub_lines: list[SubLine] = Field(default_factory=list)
    health: SeedHealth = Field(default_factory=SeedHealth)
    convergence_protocol: ConvergenceProtocol = Field(default_factory=ConvergenceProtocol)


class SeedOperation(BaseModel):
    seed_id: str
    new_status: str
    reason: str = ""
    chapter: str = ""

    @field_validator("reason", "chapter", mode="before")
    @classmethod
    def _normalize_null_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else str(value)


class TimelineEvent(BaseModel):
    event_id: str
    chapter: str = ""
    story_time: str = ""
    generated_at: str = ""
    chapter_relative_offset: int = 0
    event_type: str = ""
    description: str = ""
    characters: list[str] = Field(default_factory=list)
    location: str = ""
    is_flashback: bool = False
    flashback_depth: int = 0
    parent_event: str | None = None


class TimeJump(BaseModel):
    jump_id: str
    between: list[str] = Field(default_factory=list)
    duration: str = ""
    direction: str = "forward"
    reason: str = ""
    state_freeze: dict[str, dict[str, Any]] = Field(default_factory=dict)


class FlashbackAnnotation(BaseModel):
    flashback_id: str
    present_chapter: str = ""
    story_time_of_flashback: str = ""
    pov_character: str = ""
    trigger: str = ""
    duration: str = "partial_scene"
    key_revelation: str = ""
    state_fidelity_check: dict[str, Any] = Field(default_factory=dict)


class SnapshotData(BaseModel):
    snapshot_id: str
    chapter: str = ""
    story_time: str = ""
    characters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    world_snapshot: dict[str, Any] = Field(default_factory=dict)
    seeds_active: list[str] = Field(default_factory=list)


class POVCharacter(BaseModel):
    char_id: str
    introduced_pov: str = ""
    narrative_voice: dict[str, str] = Field(default_factory=dict)
    knowledge_model: dict[str, Any] = Field(default_factory=dict)
    timeline_deviation: int = 0


class POVChapterAssignment(BaseModel):
    chapter: str = ""
    pov: str = ""
    distance: str = "close"
    knowledge_used: list[str] = Field(default_factory=list)
    knowledge_gained: list[str] = Field(default_factory=list)
    misconception_resolved: list[str] = Field(default_factory=list)


class BalanceRules(BaseModel):
    protagonist_min_ratio: float = 0.25
    max_consecutive_non_protag: int = 8
    max_active_povs: int = 12
    per_char_max_consecutive: int = 4
    new_pov_cooldown: int = 5

class EnhancedDirection(BaseModel):
    story_seed: str = ""

    genre: str | None = None
    sub_genre: str | None = None
    tone: str | None = None
    pov: str | None = None
    structure_mode: str | None = None

    setting_type: str | None = None
    tech_level: str | None = None
    atmosphere: str | None = None
    location_hints: str | None = None

    volume_count: int | None = None
    chapters_per_volume: int | None = None
    ending_type: str | None = None

    protagonist_concept: str | None = None
    protagonist_flaw: str | None = None
    antagonist_concept: str | None = None
    supporting_count: int | None = None
    core_relationship: str | None = None
    character_suggestions: list[dict[str, str]] = Field(default_factory=list)

    def to_project_id(self) -> str:
        clean = re.sub(r"[^\w\u4e00-\u9fff-]", "_", self.story_seed.strip())[:40].strip("_")
        return clean or "untitled"

    def to_direction_string(self) -> str:
        parts = [self.story_seed] if self.story_seed else []
        if self.genre and self.sub_genre:
            parts.append(f"Genre: {self.genre}/{self.sub_genre}")
        elif self.genre:
            parts.append(f"Genre: {self.genre}")
        elif self.sub_genre:
            parts.append(f"Genre: {self.sub_genre}")
        if self.tone:
            parts.append(f"Tone: {self.tone}")
        if self.protagonist_concept:
            parts.append(f"Protagonist: {self.protagonist_concept}")
        if self.antagonist_concept:
            parts.append(f"Antagonist: {self.antagonist_concept}")
        return " | ".join(parts) if parts else ""

    def completeness_score(self) -> float:
        fields = [
            bool(self.story_seed),
            self.genre is not None,
            self.sub_genre is not None,
            self.tone is not None,
            self.pov is not None,
            self.structure_mode is not None,
            self.setting_type is not None,
            self.atmosphere is not None,
            self.location_hints is not None,
            self.protagonist_concept is not None,
            self.protagonist_flaw is not None,
            self.antagonist_concept is not None,
        ]
        return sum(fields) / len(fields)

    def stage_completeness(self) -> dict[str, tuple[float, list[str]]]:
        stages: dict[str, tuple[float, list[str]]] = {}
        s1_fields = [bool(self.story_seed)]
        s1_missing = ["Story idea"] if not self.story_seed else []
        stages["Story Seed"] = (sum(s1_fields) / max(len(s1_fields), 1), s1_missing)
        s2_fields = [self.genre is not None, self.tone is not None, self.pov is not None, self.structure_mode is not None]
        s2_names = ["Genre", "Tone", "Point of view", "Structure"]
        s2_missing = [n for n, v in zip(s2_names, s2_fields) if not v]
        stages["Genre & Tone"] = (sum(s2_fields) / max(len(s2_fields), 1), s2_missing)
        s3_fields = [self.setting_type is not None, self.atmosphere is not None, self.location_hints is not None]
        s3_names = ["Setting", "Atmosphere", "Main locations"]
        s3_missing = [n for n, v in zip(s3_names, s3_fields) if not v]
        stages["World"] = (sum(s3_fields) / max(len(s3_fields), 1), s3_missing)
        s4_fields = [self.volume_count is not None, self.chapters_per_volume is not None]
        s4_names = ["Volumes", "Chapters per volume"]
        s4_missing = [n for n, v in zip(s4_names, s4_fields) if not v]
        stages["Narrative"] = (sum(s4_fields) / max(len(s4_fields), 1), s4_missing)
        s5_fields = [self.protagonist_concept is not None, self.protagonist_flaw is not None, self.antagonist_concept is not None]
        s5_names = ["Protagonist", "Protagonist's flaw", "Antagonist"]
        s5_missing = [n for n, v in zip(s5_names, s5_fields) if not v]
        stages["Characters"] = (sum(s5_fields) / max(len(s5_fields), 1), s5_missing)
        return stages

    def to_enriched_task_input(self, agent_id: str) -> dict[str, str]:
        base: dict[str, str] = {"direction": self.to_direction_string()}
        if agent_id == "genre-specialist":
            if self.genre:
                base["preferred_genre"] = self.genre
            if self.sub_genre:
                base["preferred_sub_genre"] = self.sub_genre
            if self.tone:
                base["preferred_tone"] = self.tone
            if self.pov:
                base["preferred_pov"] = self.pov
            if self.structure_mode:
                base["preferred_structure_mode"] = self.structure_mode
        elif agent_id == "world-builder":
            if self.setting_type:
                base["preferred_setting_type"] = self.setting_type
            if self.atmosphere:
                base["preferred_atmosphere"] = self.atmosphere
            if self.location_hints:
                base["preferred_locations"] = self.location_hints
            if self.tech_level:
                base["preferred_tech_level"] = self.tech_level
        elif agent_id == "narrative-designer-init":
            if self.volume_count:
                base["preferred_volumes"] = str(self.volume_count)
            if self.chapters_per_volume:
                base["preferred_chapters_per_volume"] = str(self.chapters_per_volume)
            if self.structure_mode:
                base["preferred_structure_mode"] = self.structure_mode
            if self.ending_type:
                base["preferred_ending_type"] = self.ending_type
            if self.protagonist_concept:
                base["protagonist_hint"] = self.protagonist_concept
            if self.protagonist_flaw:
                base["protagonist_flaw"] = self.protagonist_flaw
            if self.antagonist_concept:
                base["antagonist_hint"] = self.antagonist_concept
            if self.supporting_count is not None:
                base["supporting_count"] = str(self.supporting_count)
            if self.core_relationship:
                base["core_relationship"] = self.core_relationship
            if self.character_suggestions:
                base["character_roles"] = json.dumps(self.character_suggestions, ensure_ascii=False)
        elif agent_id == "character-psychologist-init":
            # The other choices may hold secrets. The Narrative Designer turns them into public cast notes.
            if self.protagonist_concept:
                base["protagonist_hint"] = self.protagonist_concept
            if self.protagonist_flaw:
                base["protagonist_flaw"] = self.protagonist_flaw
        return base



class ChapterState(BaseModel):
    project_id: str
    chapter_seq: int
    l2_snapshot_path: Optional[str] = None
    n4_narrative_decision: dict[str, Any] = Field(default_factory=dict)
    n5_beat_sheet: Optional[BeatSheet] = None
    n3_character_audit: dict[str, Any] = Field(default_factory=dict)
    n6_dialog_scene: dict[str, Any] = Field(default_factory=dict)
    n7_prose: str = ""
    chapter_summary: Optional[ChapterSummary] = None
    n8_beta_report: dict[str, Any] = Field(default_factory=dict)
    n9_critic_report: dict[str, Any] = Field(default_factory=dict)
    n10_cover_output: dict[str, Any] = Field(default_factory=dict)
    reject_count: int = 0
    revise_loop_count: int = 0
    # "prose": edit the last draft. "plan": go back to the beat sheet. Empty before any revision.
    revise_scope: str = ""
    revise_notes: list[str] = Field(default_factory=list)
    # The current draft was sent back once because parts of it were not in English.
    language_retry: bool = False
    # node -> reason, for nodes whose LLM output was unusable and fell back to defaults
    fallbacks: dict[str, str] = Field(default_factory=dict)
    final_chapter: Optional[dict[str, Any]] = None
