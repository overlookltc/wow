import logging
from typing import Any

from ai_novel.memory.character_graph import CharacterGraph

logger = logging.getLogger(__name__)

_SENTIMENT_CHANGE_THRESHOLD = 0.6


class GraphValidator:
    """Validates Character Graph integrity — sentiment consistency, OOC
    relationship transitions, orphan node detection."""

    def __init__(self, cg: CharacterGraph):
        self.cg = cg

    def check_sentiment_jump(
        self,
        edge_id: str,
        new_from_perspective: float,
        new_to_perspective: float,
    ) -> dict[str, Any]:
        edge = None
        for e in self.cg.edges:
            if e.edge_id == edge_id:
                edge = e
                break
        if edge is None:
            return {"alert": False, "reason": "unknown_edge"}

        old_from = edge.sentiment.get("from_perspective", 0.0)
        old_to = edge.sentiment.get("to_perspective", 0.0)
        delta_from = abs(new_from_perspective - old_from)
        delta_to = abs(new_to_perspective - old_to)

        if delta_from > _SENTIMENT_CHANGE_THRESHOLD or delta_to > _SENTIMENT_CHANGE_THRESHOLD:
            return {
                "alert": True,
                "severity": "warning",
                "edge_id": edge_id,
                "from_char": edge.from_id,
                "to_char": edge.to_id,
                "delta_from": delta_from,
                "delta_to": delta_to,
                "reason": f"Sudden relationship change: from_perspective {old_from:.2f}→{new_from_perspective:.2f}, to_perspective {old_to:.2f}→{new_to_perspective:.2f}",
            }
        return {"alert": False}

    def check_orphan_nodes(self) -> list[str]:
        orphans = []
        for n in self.cg.nodes:
            if n.lifecycle.status not in ("active", "dormant"):
                continue
            if n.type == "cameo":
                continue
            edges = self.cg.get_edges_for(n.char_id)
            if not edges:
                orphans.append(n.char_id)
        return orphans

    def check_isolated_edges(self) -> list[str]:
        active_ids = {n.char_id for n in self.cg.nodes if n.lifecycle.status != "retired"}
        isolated = []
        for e in self.cg.edges:
            if e.from_id not in active_ids or e.to_id not in active_ids:
                isolated.append(e.edge_id)
        return isolated

    def check_arc_stagnation(self) -> list[dict[str, Any]]:
        issues = []
        for n in self.cg.nodes:
            if n.lifecycle.status != "active":
                continue
            if n.tier not in ("S", "A", "B"):
                continue
            if n.lifecycle.chapters_since_last >= 15 and n.arc.progress_percent < 80:
                issues.append({
                    "char_id": n.char_id,
                    "arc_phase": n.arc.current_phase,
                    "progress": n.arc.progress_percent,
                    "chapters_since": n.lifecycle.chapters_since_last,
                    "issue": f"Character arc stalled: no progress for {n.lifecycle.chapters_since_last} chapters",
                })
        return issues
