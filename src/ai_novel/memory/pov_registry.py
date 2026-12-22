"""PostgreSQL-backed POV registry storing state in ``l2_documents`` via ``L2Store``."""
from __future__ import annotations

import copy
import logging
import re
from datetime import datetime, timezone
from typing import Any

import psycopg

from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument, BalanceRules, POVChapterAssignment, POVCharacter
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

_MODULE_NAME = "POV_Registry"
_DEFAULT_PAYLOAD: dict[str, Any] = {
    "pov_characters": [],
    "chapter_assignments": [],
    "balance_rules": {},
    "cross_pov_consistency": [],
}


class POVRegistry:
    """Manages POV character roster, chapter assignments, knowledge model, and balance rules."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._l2 = L2Store(self.project_id)

    def load(self, conn: psycopg.Connection[Any] | None = None) -> dict[str, Any]:
        doc = self._l2.read(_MODULE_NAME, conn=conn)
        default = copy.deepcopy(_DEFAULT_PAYLOAD)
        if doc is None:
            return default
        business = dict(doc.payload)
        for key, value in default.items():
            if key not in business:
                business[key] = value
        return business

    def save(
        self,
        data: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(data, dict):
            raise ValueError(f"POV registry payload must be a dict, got {type(data).__name__}")
        # Fail closed if the existing row is corrupt instead of overwriting it silently.
        self._l2.read(_MODULE_NAME, conn=conn)
        doc = AMSDocument(
            agent_id="pov-registry",
            module_name=_MODULE_NAME,
            module_type="L2_GLOBAL_STATE",
            update_timestamp=datetime.now(timezone.utc),
            updated_by="pov-registry",
            payload=data,
        )
        self._l2.write(doc, conn=conn)

    def register_pov(
        self,
        char_id: str,
        chapter: str,
        distance: str = "close",
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        data = self.load(conn=conn)
        for pc in data["pov_characters"]:
            if pc["char_id"] == char_id:
                return
        pov = POVCharacter(
            char_id=char_id,
            introduced_pov=chapter,
            narrative_voice={"distance": distance, "tense": "present_within_past"},
        )
        data["pov_characters"].append(pov.model_dump())
        self.save(data, conn=conn)

    def assign_chapter(
        self,
        chapter: str,
        pov_char: str,
        distance: str = "close",
        knowledge_used: list[str] | None = None,
        knowledge_gained: list[str] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        data = self.load(conn=conn)
        assignment = POVChapterAssignment(
            chapter=chapter,
            pov=pov_char,
            distance=distance,
            knowledge_used=knowledge_used or [],
            knowledge_gained=knowledge_gained or [],
        )
        data["chapter_assignments"].append(assignment.model_dump())
        self.save(data, conn=conn)

    def get_pov_for_chapter(
        self,
        chapter: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> str | None:
        data = self.load(conn=conn)
        for a in data["chapter_assignments"]:
            if a["chapter"] == chapter:
                return a["pov"]
        return None

    def balance_check(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        data = self.load(conn=conn)
        assignments = data.get("chapter_assignments", [])
        total = len(assignments)
        if total == 0:
            return {
                "protag_ratio": 1.0,
                "consecutive_non_protag": 0,
                "active_povs": 0,
                "per_char_consecutive": 0,
                "new_povs_in_cooldown": 0,
                "within_limits": True,
                "issues": [],
                "hard_constraint_triggered": False,
            }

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

        # Trailing run of the same non-protagonist POV.
        trailing_same = 0
        trailing_pov: str | None = None
        for a in reversed(assignments):
            pov = a.get("pov")
            if pov == protag:
                break
            if trailing_pov is None:
                trailing_pov = pov
            if pov == trailing_pov:
                trailing_same += 1
            else:
                break

        # New non-protagonist POVs introduced within the recent cooldown window.
        chapter_nums = [self._chapter_number(a.get("chapter", "")) for a in assignments]
        last_chapter_num = chapter_nums[-1] if chapter_nums else None
        cooldown = max(int(rules.new_pov_cooldown or 0), 0)
        cooldown_start_num = (
            last_chapter_num - cooldown + 1 if last_chapter_num is not None else None
        )
        recent_chapter_strings = (
            {a.get("chapter", "") for a in assignments[-cooldown:]} if cooldown else set()
        )

        def _is_recent(index: int | None = None, chapter: str | None = None) -> bool:
            if cooldown <= 0:
                return False
            if chapter is not None and chapter_nums:
                num = self._chapter_number(chapter)
                if num is not None and cooldown_start_num is not None and last_chapter_num is not None:
                    return cooldown_start_num <= num <= last_chapter_num
                return chapter in recent_chapter_strings
            if index is not None:
                if (
                    index >= 0
                    and chapter_nums
                    and chapter_nums[index] is not None
                    and cooldown_start_num is not None
                    and last_chapter_num is not None
                ):
                    return cooldown_start_num <= chapter_nums[index] <= last_chapter_num
                return (len(assignments) - 1 - index) < cooldown
            return False

        first_seen_indices: dict[str, int] = {}
        for idx, a in enumerate(assignments):
            pov = a.get("pov")
            if pov and pov != protag and pov not in first_seen_indices:
                first_seen_indices[pov] = idx

        new_pov_chars: set[str] = {
            pov for pov, idx in first_seen_indices.items() if _is_recent(index=idx)
        }
        for pc in data.get("pov_characters", []):
            cid = pc.get("char_id")
            if not cid or cid == protag or cid in first_seen_indices:
                continue
            if _is_recent(chapter=pc.get("introduced_pov", "")):
                new_pov_chars.add(cid)
        new_povs_in_cooldown = len(new_pov_chars)

        issues = []
        if protag_ratio < rules.protagonist_min_ratio:
            issues.append(
                f"Protagonist POV share {protag_ratio:.0%} is below the minimum {rules.protagonist_min_ratio:.0%}"
            )
        if consecutive >= rules.max_consecutive_non_protag:
            issues.append(
                f"{consecutive} consecutive non-protagonist POV chapters reach the limit of {rules.max_consecutive_non_protag}"
            )
        if active_povs > rules.max_active_povs:
            issues.append(f"{active_povs} recently active POVs exceed the limit of {rules.max_active_povs}")
        if trailing_same > rules.per_char_max_consecutive:
            issues.append(
                f"The last {trailing_same} chapters share the non-protagonist POV {trailing_pov}, "
                f"over the limit of {rules.per_char_max_consecutive}"
            )
        if new_povs_in_cooldown > 1:
            issues.append(
                f"{new_povs_in_cooldown} new POVs introduced in the last {rules.new_pov_cooldown} chapters exceed the limit of 1"
            )

        hard_constraint = (
            protag_ratio < rules.protagonist_min_ratio
            or consecutive >= rules.max_consecutive_non_protag
        )

        return {
            "protag_ratio": protag_ratio,
            "consecutive_non_protag": consecutive,
            "active_povs": active_povs,
            "per_char_consecutive": trailing_same,
            "new_povs_in_cooldown": new_povs_in_cooldown,
            "within_limits": len(issues) == 0,
            "issues": issues,
            "hard_constraint_triggered": hard_constraint,
        }

    @staticmethod
    def _chapter_number(chapter: Any) -> int | None:
        match = re.search(r"(\d+)\s*$", str(chapter or ""))
        return int(match.group(1)) if match else None

    def get_balance_rules(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> BalanceRules:
        data = self.load(conn=conn)
        rules_data = data.get("balance_rules", {})
        return BalanceRules(**rules_data) if rules_data else BalanceRules()
