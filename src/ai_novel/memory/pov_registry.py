import json
import logging
from pathlib import Path
from typing import Any

from ai_novel.memory.l2_store import coerce_ams_business, read_ams_envelope
from ai_novel.models import POVCharacter, POVChapterAssignment, BalanceRules
from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)


class POVRegistry:
    """Manages POV character roster, chapter assignments, knowledge model, and balance rules."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self._registry_dir = self.root / "l2_nusg"
        self._registry_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self._registry_dir / "POV_Registry.json"
        self._ams_envelope: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        default = {"pov_characters": [], "chapter_assignments": [], "balance_rules": {}, "cross_pov_consistency": []}
        if not self._registry_path.exists():
            self._ams_envelope = None
            return default
        data = json.loads(self._registry_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"POV registry is not a JSON object: {self._registry_path}")
        envelope, business = coerce_ams_business(data, default)
        self._ams_envelope = envelope
        return business

    def save(self, data: dict[str, Any]) -> None:
        envelope = self._ams_envelope if self._ams_envelope is not None else read_ams_envelope(self._registry_path)
        if envelope is not None:
            envelope["payload"] = data
            self._ams_envelope = envelope
            data = envelope
        atomic_write_json(self._registry_path, data, ensure_ascii=False)

    def register_pov(
        self,
        char_id: str,
        chapter: str,
        distance: str = "close",
    ) -> None:
        data = self.load()
        for pc in data["pov_characters"]:
            if pc["char_id"] == char_id:
                return
        pov = POVCharacter(
            char_id=char_id,
            introduced_pov=chapter,
            narrative_voice={"distance": distance, "tense": "present_within_past"},
        )
        data["pov_characters"].append(pov.model_dump())
        self.save(data)

    def assign_chapter(
        self,
        chapter: str,
        pov_char: str,
        distance: str = "close",
        knowledge_used: list[str] | None = None,
        knowledge_gained: list[str] | None = None,
    ) -> None:
        data = self.load()
        assignment = POVChapterAssignment(
            chapter=chapter,
            pov=pov_char,
            distance=distance,
            knowledge_used=knowledge_used or [],
            knowledge_gained=knowledge_gained or [],
        )
        data["chapter_assignments"].append(assignment.model_dump())
        self.save(data)

    def get_pov_for_chapter(self, chapter: str) -> str | None:
        data = self.load()
        for a in data["chapter_assignments"]:
            if a["chapter"] == chapter:
                return a["pov"]
        return None

    def balance_check(self) -> dict[str, Any]:
        data = self.load()
        assignments = data.get("chapter_assignments", [])
        total = len(assignments)
        if total == 0:
            return {"within_limits": True}

        rules_data = data.get("balance_rules", {})
        rules = BalanceRules(**rules_data) if rules_data else BalanceRules()

        protag = "PROTAG"
        protag_count = sum(1 for a in assignments if a["pov"] == protag)
        protag_ratio = protag_count / total

        consecutive = 0
        for a in reversed(assignments):
            if a["pov"] == protag:
                break
            consecutive += 1

        active_povs = len({a["pov"] for a in assignments[-20:]})

        issues = []
        if protag_ratio < rules.protagonist_min_ratio:
            issues.append(f"主角POV占比{protag_ratio:.0%}低于下限{rules.protagonist_min_ratio:.0%}")

        return {
            "protag_ratio": protag_ratio,
            "consecutive_non_protag": consecutive,
            "active_povs": active_povs,
            "within_limits": len(issues) == 0,
            "issues": issues,
            "hard_constraint_triggered": protag_ratio < rules.protagonist_min_ratio,
        }

    def get_balance_rules(self) -> BalanceRules:
        data = self.load()
        rules_data = data.get("balance_rules", {})
        return BalanceRules(**rules_data) if rules_data else BalanceRules()
