import math
import logging
from typing import Any

from ai_novel.models import (
    Seed,
    SubLine,
    SeedHealth,
    ConvergenceProtocol,
    SeedOperation,
)

logger = logging.getLogger(__name__)

_STATUS_RANK = {
    "planted": 1, "foreshadowed": 2, "confirmed": 3,
    "advanced": 4, "climax": 5, "resolved": 6,
}

_DORMANCY_LIMITS = {"main": 5, "sub_line": 8, "world_thread": 15, "character_thread": 30}


# Template for per-volume convergence gates (see build_volume_gates).
GATE_CHECK_WINDOW = 0.2          # gate is checked over the last 20% of a volume
GATE_RESOLVED_RATIO_SPAN = 0.6   # non-final volumes: cumulative resolved share = 0.6 * i/N
GATE_FINAL_RESOLVED_RATIO = 0.8  # final volume: 80% of all seeds resolved


def locate_volume(volume_structure: Any, chapter_seq: int) -> tuple[int, int]:
    """Map a global chapter number to (volume, chapter_in_volume).

    Chapters past the planned structure stay in the last volume.
    """
    vols = [v for v in (volume_structure or []) if isinstance(v, dict)]
    vols.sort(key=lambda v: v.get("volume", 0))
    start = 0
    for i, v in enumerate(vols):
        size = int(v.get("chapters", 0) or 0)
        is_last = i == len(vols) - 1
        if chapter_seq <= start + size or is_last:
            return int(v.get("volume", i + 1) or i + 1), chapter_seq - start
        start += size
    return 1, chapter_seq


def build_volume_gates(volume_structure: Any) -> list[dict[str, Any]]:
    """Derive per-volume convergence gates from the planned volume structure.

    Target status for main seeds: first volume "confirmed", last "resolved",
    second-to-last (when there are >= 3 volumes) "climax", others "advanced".
    Resolved-seed requirements are ratios of the seed pool at check time, so
    they scale as seeds are planted during serialization.
    """
    vols = sorted(
        (v for v in (volume_structure or []) if isinstance(v, dict) and int(v.get("chapters", 0) or 0) > 0),
        key=lambda v: int(v.get("volume", 0) or 0),
    )
    n = len(vols)
    gates: list[dict[str, Any]] = []
    for i, v in enumerate(vols, start=1):
        chapters = int(v["chapters"])
        if i == n:
            target, ratio = "resolved", GATE_FINAL_RESOLVED_RATIO
        else:
            if i == 1:
                target = "confirmed"
            elif n >= 3 and i == n - 1:
                target = "climax"
            else:
                target = "advanced"
            ratio = round(GATE_RESOLVED_RATIO_SPAN * i / n, 3)
        window = max(1, round(chapters * GATE_CHECK_WINDOW))
        gates.append({
            "volume": int(v.get("volume", i) or i),
            "end_chapter": chapters,
            "check_from_chapter": chapters - window + 1,
            "minimum_seed_advancement": {
                "main_seeds_advanced_to": target,
                "min_resolved_ratio": ratio,
            },
            "source": "template",
        })
    return gates


class SeedManager:
    """Manages the seed state machine, dormancy detection, and convergence checks."""

    def __init__(self, payload: dict[str, Any] | None = None):
        data = payload or {}
        seeds_raw = data.get("seeds", [])
        sub_lines_raw = data.get("sub_lines", [])
        health_raw = data.get("health", {})
        conv_raw = data.get("convergence_protocol", {})

        self.seeds: list[Seed] = [Seed(**s) for s in seeds_raw]
        self.sub_lines: list[SubLine] = [SubLine(**sl) for sl in sub_lines_raw]
        self.health: SeedHealth = SeedHealth(**health_raw)
        self.convergence_protocol: ConvergenceProtocol = ConvergenceProtocol(**conv_raw)

    def to_payload(self) -> dict[str, Any]:
        return {
            "seeds": [s.model_dump() for s in self.seeds],
            "sub_lines": [sl.model_dump() for sl in self.sub_lines],
            "health": self.health.model_dump(),
            "convergence_protocol": self.convergence_protocol.model_dump(),
        }

    def get_seed(self, seed_id: str) -> Seed | None:
        for s in self.seeds:
            if s.seed_id == seed_id:
                return s
        return None

    def plant_seed(
        self,
        seed_id: str,
        title: str,
        content: str = "",
        seed_type: str = "main",
        priority: str = "B",
        chapter: str = "",
    ) -> Seed:
        seed = Seed(
            seed_id=seed_id,
            title=title,
            content=content,
            type=seed_type,
            priority=priority,
            planted_at=chapter,
            status_since=chapter,
            planted_by="AGENT_4",
            status="planted",
        )
        self.seeds.append(seed)
        return seed

    def apply_operation(self, op: SeedOperation) -> bool:
        if op.new_status not in _STATUS_RANK:
            logger.warning(
                "Invalid seed status %r for seed %s; ignoring operation",
                op.new_status,
                op.seed_id,
            )
            return False

        seed = self.get_seed(op.seed_id)
        if seed is None:
            logger.warning("Seed %s not found", op.seed_id)
            return False

        old_status = seed.status
        if _STATUS_RANK[op.new_status] < _STATUS_RANK.get(old_status, 0):
            logger.warning(
                "Refusing seed status regression for %s: %r -> %r",
                op.seed_id,
                old_status,
                op.new_status,
            )
            return False
        if old_status == op.new_status:
            seed.dormancy_counter = 0
            seed.recovery = None
            return True

        seed.status = op.new_status
        seed.status_since = op.chapter
        seed.dormancy_counter = 0
        seed.recovery = None
        seed.last_advanced = op.chapter

        seed.status_history.append({
            "from": old_status,
            "to": op.new_status,
            "chapter": op.chapter,
            "event": op.reason,
        })

        if op.new_status == "resolved":
            seed.resolution_chapter = op.chapter
            seed.resolution_summary = op.reason

        self._update_sub_line(seed)
        return True

    def apply_operations(self, ops: list[dict[str, Any]], chapter: str) -> int:
        count = 0
        for op_dict in ops:
            if not isinstance(op_dict, dict):
                continue
            seed_id, new_status = op_dict.get("seed_id"), op_dict.get("new_status")
            if not isinstance(seed_id, str) or not isinstance(new_status, str):
                logger.warning("Ignoring seed operation without a usable id and status: %r", op_dict)
                continue
            op = SeedOperation(
                seed_id=seed_id,
                new_status=new_status,
                reason=op_dict.get("reason", ""),
                chapter=chapter,
            )
            if self.apply_operation(op):
                count += 1
        return count

    def increment_dormancy(self, exclude_ids: set[str] | None = None) -> None:
        excluded = exclude_ids or set()
        for seed in self.seeds:
            if seed.status == "resolved" or seed.seed_id in excluded:
                continue
            seed.dormancy_counter += 1
            limit = _DORMANCY_LIMITS.get(seed.type, 15)
            if seed.dormancy_counter >= limit:
                seed.recovery = f"MANDATORY: {seed.seed_id} dormant for {seed.dormancy_counter} chapters (limit: {limit}) — must be advanced in next chapter"

        # Rebuild alerts from current state instead of appending forever.
        alerts: list[dict[str, Any]] = []
        for seed in self.seeds:
            limit = _DORMANCY_LIMITS.get(seed.type, 15)
            if seed.status == "resolved" or seed.dormancy_counter < limit:
                seed.recovery = None
                continue
            alerts.append({
                "severity": "critical" if seed.priority in ("S", "A") else "warning",
                "seed_id": seed.seed_id,
                "reason": f"dormant too long ({seed.dormancy_counter}/{limit} chapters)",
                "action": "mandatory_recovery_in_next_chapter",
            })
        self.health.alerts = alerts

    def convergence_check(self, volume: int, chapter_in_volume: int) -> dict[str, Any]:
        gates = self.convergence_protocol.per_volume_gates
        gate = next((g for g in gates if g.get("volume") == volume), None)
        if gate is None and all("volume" not in g for g in gates) and 0 < volume <= len(gates):
            gate = gates[volume - 1]  # legacy gates without a "volume" key are positional
        if gate is None:
            return {"gate": "PASS", "constraint": None}

        end_chapter = gate.get("end_chapter", 999)
        check_from = gate.get("check_from_chapter", end_chapter)
        if chapter_in_volume < check_from:
            return {"gate": "PASS", "constraint": None}

        min_advancement = gate.get("minimum_seed_advancement", {})
        main_seeds = [s for s in self.seeds if s.type == "main"]
        target = min_advancement.get("main_seeds_advanced_to", "confirmed")
        target_rank = _STATUS_RANK.get(target, 2)
        at_target = sum(1 for s in main_seeds if _STATUS_RANK.get(s.status, 0) >= target_rank)
        ratio = at_target / len(main_seeds) if main_seeds else 1.0

        min_resolved = max(
            int(min_advancement.get("min_resolved_seeds", 0) or 0),
            math.ceil(float(min_advancement.get("min_resolved_ratio", 0) or 0) * len(self.seeds)),
        )
        resolved = sum(1 for s in self.seeds if s.status == "resolved")

        if ratio < 0.4 or resolved < min_resolved:
            return {
                "gate": "FAIL",
                "constraint": "HARD",
                "message": f"only {ratio*100:.0f}% of main seeds reached {target} (goal 60%); {resolved} resolved (goal {min_resolved})",
                "pending_seeds": [s.seed_id for s in main_seeds if _STATUS_RANK.get(s.status, 0) < target_rank],
            }

        if ratio < 0.6:
            return {
                "gate": "WARN",
                "constraint": "SOFT",
                "message": f"{ratio*100:.0f}% of main seeds reached {target}; move them faster",
            }

        return {"gate": "PASS", "constraint": None}

    def compute_health(self, current_chapter: int | None = None) -> None:
        self.health.total_seeds = len(self.seeds)
        self.health.resolved = sum(1 for s in self.seeds if s.status == "resolved")
        self.health.active = self.health.total_seeds - self.health.resolved
        self.health.dormant_beyond_limit = sum(
            1 for s in self.seeds
            if s.status != "resolved"
            and s.dormancy_counter >= _DORMANCY_LIMITS.get(s.type, 15)
        )
        if current_chapter is None:
            self.health.overdue = 0
        else:
            self.health.overdue = sum(
                1 for s in self.seeds
                if s.status != "resolved"
                and s.target_chapter_range
                and len(s.target_chapter_range) >= 2
                and s.target_chapter_range[1] > 0
                and current_chapter > s.target_chapter_range[1]
            )
        self.health.resolution_rate = f"{self.health.resolved}/{self.health.total_seeds}"
        main_seeds = [s for s in self.seeds if s.type == "main"]
        advanced = sum(1 for s in main_seeds if s.status in ("advanced", "climax", "resolved"))
        self.health.main_line_health = advanced / len(main_seeds) if main_seeds else 1.0

    def _update_sub_line(self, seed: Seed) -> None:
        if not seed.sub_line_id:
            return
        for sl in self.sub_lines:
            if sl.sub_line_id == seed.sub_line_id:
                sl.last_advanced = seed.last_advanced
                sl.hints_since_last = 0
                if seed.type == "sub_line":
                    sl.status = "developing"
                break
