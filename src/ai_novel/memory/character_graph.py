import logging
from typing import Any

from ai_novel.models import (
    CharacterNode,
    RelationshipEdge,
    AppearanceLog,
    LineageData,
)

logger = logging.getLogger(__name__)

_DORMANCY_THRESHOLD = 30


class CharacterGraph:
    """Read/write interface for the Character_Graph L2 module."""

    def __init__(self, payload: dict[str, Any] | None = None):
        data = payload or {}
        nodes_raw = data.get("nodes", [])
        edges_raw = data.get("edges", [])
        log_raw = data.get("appearance_log", [])
        lineages_raw = data.get("lineages", [])

        self.nodes: list[CharacterNode] = [CharacterNode(**n) for n in nodes_raw]
        self.edges: list[RelationshipEdge] = [RelationshipEdge(**e) for e in edges_raw]
        self._dedupe_edges()
        self.appearance_log: list[AppearanceLog] = [AppearanceLog(**a) for a in log_raw]
        self.state_changes: list[dict[str, Any]] = data.get("state_changes", [])
        self.lineages: list[LineageData] = [LineageData(**ln) for ln in lineages_raw]
        self.cross_references: dict[str, dict[str, Any]] = data.get("cross_references", {})
        self.global_metrics: dict[str, Any] = data.get("global_metrics", {})

    def to_payload(self) -> dict[str, Any]:
        return {
            "nodes": [n.model_dump() for n in self.nodes],
            "edges": [e.model_dump() for e in self.edges],
            "appearance_log": [a.model_dump() for a in self.appearance_log],
            "state_changes": self.state_changes,
            "lineages": [ln.model_dump() for ln in self.lineages],
            "cross_references": self.cross_references,
            "global_metrics": self.global_metrics,
        }

    def get_node(self, char_id: str) -> CharacterNode | None:
        for n in self.nodes:
            if n.char_id == char_id:
                return n
        return None

    def find_node_by_name(self, name: str) -> CharacterNode | None:
        target = name.strip()
        for n in self.nodes:
            if n.name.strip() == target:
                return n
        return None

    def allocate_char_id(self, prefix: str = "CHAR_N") -> str:
        """Return a char_id not used by any existing node (e.g. CHAR_N001)."""
        used = {n.char_id for n in self.nodes}
        k = 1
        while f"{prefix}{k:03d}" in used:
            k += 1
        return f"{prefix}{k:03d}"

    def get_or_create_node(self, char_id: str, name: str = "", char_type: str = "supporting", tier: str = "B") -> CharacterNode:
        node = self.get_node(char_id)
        if node is None:
            node = CharacterNode(char_id=char_id, name=name or char_id, type=char_type, tier=tier)
            self.nodes.append(node)
        return node

    def get_active_allies(self, char_id: str) -> list[RelationshipEdge]:
        return [
            e for e in self.edges
            if (e.from_id == char_id or e.to_id == char_id)
            and e.direction in ("friendly", "intimate")
            and e.status == "active"
        ]

    def get_active_rivals(self, char_id: str) -> list[RelationshipEdge]:
        return [
            e for e in self.edges
            if (e.from_id == char_id or e.to_id == char_id)
            and e.direction == "hostile"
            and e.status == "active"
        ]

    def get_characters_by_location(self, location: str) -> list[CharacterNode]:
        return [n for n in self.nodes if n.location.get("current") == location]

    def get_characters_by_faction(self, faction_id: str) -> list[CharacterNode]:
        return [n for n in self.nodes if n.faction_id == faction_id]

    def get_dormant_characters(self, threshold: int = _DORMANCY_THRESHOLD) -> list[CharacterNode]:
        return [n for n in self.nodes if n.lifecycle.chapters_since_last >= threshold and n.lifecycle.status == "active"]

    def get_characters_needing_attention(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for n in self.nodes:
            if n.lifecycle.status != "active":
                continue
            reasons: list[str] = []
            if n.lifecycle.chapters_since_last >= _DORMANCY_THRESHOLD and n.tier in ("S", "A"):
                reasons.append(f"has not appeared for {n.lifecycle.chapters_since_last} chapters")
            if n.tier == "C" and len(self.get_edges_for(n.char_id)) == 0:
                reasons.append("tier C character with no relationships; consider retiring them")
            if n.arc.progress_percent >= 100 and n.arc.current_phase >= 5:
                reasons.append("character arc is finished; consider marking it complete")
            if reasons:
                results.append({"char_id": n.char_id, "name": n.name, "reasons": reasons})
        return results

    def get_edges_for(self, char_id: str) -> list[RelationshipEdge]:
        return [e for e in self.edges if e.from_id == char_id or e.to_id == char_id]

    @staticmethod
    def _edge_pair_key(from_id: str, to_id: str) -> tuple[str, str]:
        return (from_id, to_id) if from_id <= to_id else (to_id, from_id)

    @staticmethod
    def _merge_edge_metadata(canonical: RelationshipEdge, earlier: RelationshipEdge) -> None:
        """Fill missing metadata on the later canonical edge from an earlier duplicate."""
        # Only fill empty string fields; never overwrite canonical metadata.
        for field in ("since_chapter", "last_affected", "affecting_event", "resolution_hint"):
            if not getattr(canonical, field) and getattr(earlier, field):
                setattr(canonical, field, getattr(earlier, field))
        default_sentiment = {"from_perspective": 0.0, "to_perspective": 0.0}
        if canonical.sentiment == default_sentiment and earlier.sentiment != default_sentiment:
            if canonical.from_id != earlier.from_id:
                canonical.sentiment = {
                    "from_perspective": earlier.sentiment.get("to_perspective", 0.0),
                    "to_perspective": earlier.sentiment.get("from_perspective", 0.0),
                }
            else:
                canonical.sentiment = dict(earlier.sentiment)

    def _dedupe_edges(self) -> None:
        """Collapse historical duplicates; the last edge in the list is canonical."""
        merged: list[RelationshipEdge] = []
        by_pair: dict[tuple[str, str], int] = {}
        for edge in self.edges:
            key = self._edge_pair_key(edge.from_id, edge.to_id)
            index = by_pair.get(key)
            if index is None:
                by_pair[key] = len(merged)
                merged.append(edge)
            else:
                canonical = edge
                self._merge_edge_metadata(canonical, merged[index])
                merged[index] = canonical
        self.edges = merged

    def get_edge_between(self, from_id: str, to_id: str) -> RelationshipEdge | None:
        for e in self.edges:
            if e.from_id == from_id and e.to_id == to_id:
                return e
            if e.from_id == to_id and e.to_id == from_id:
                return e
        return None

    def add_edge(
        self,
        from_id: str,
        to_id: str,
        relation_type: str = "ally",
        intensity: float = 0.5,
        direction: str = "neutral",
    ) -> RelationshipEdge:
        self._dedupe_edges()
        existing = self.get_edge_between(from_id, to_id)
        if existing:
            # Update in place so metadata (sentiment/status/history fields) survives.
            existing.relation_type = relation_type
            existing.intensity = intensity
            existing.direction = direction
            return existing
        highest = 0
        for e in self.edges:
            raw = str(e.edge_id)
            if raw.startswith("EDGE_"):
                try:
                    highest = max(highest, int(raw.split("_", 1)[1]))
                except ValueError:
                    continue
        edge = RelationshipEdge(
            edge_id=f"EDGE_{highest + 1:03d}",
            from_id=from_id,
            to_id=to_id,
            relation_type=relation_type,
            intensity=intensity,
            direction=direction,
        )
        self.edges.append(edge)
        return edge

    def update_sentiment(self, edge_id: str, from_perspective: float, to_perspective: float) -> bool:
        for e in self.edges:
            if e.edge_id == edge_id:
                e.sentiment["from_perspective"] = max(-1.0, min(1.0, from_perspective))
                e.sentiment["to_perspective"] = max(-1.0, min(1.0, to_perspective))
                return True
        return False

    def add_appearance(
        self,
        char_id: str,
        chapter: str,
        role: str = "supporting",
        key_action: str = "",
        state_snapshot: dict[str, Any] | None = None,
    ) -> None:
        entry = AppearanceLog(
            char_id=char_id,
            chapter=chapter,
            role_in_chapter=role,
            key_action=key_action,
            state_snapshot=state_snapshot or {},
        )
        chapter_already_seen = any(item.chapter == chapter for item in self.appearance_log)
        self.appearance_log.append(entry)
        appeared = {item.char_id for item in self.appearance_log if item.chapter == chapter}

        if not chapter_already_seen:
            for n in self.nodes:
                if n.char_id in appeared or n.lifecycle.status != "active":
                    continue
                n.lifecycle.chapters_since_last += 1
                if n.lifecycle.chapters_since_last >= _DORMANCY_THRESHOLD:
                    n.lifecycle.dormancy_warning = True

        for n in self.nodes:
            if n.char_id in appeared:
                n.lifecycle.last_appearance = chapter
                n.lifecycle.chapters_since_last = 0
                n.lifecycle.dormancy_warning = False

    def promote_tier(self, char_id: str, new_tier: str, reason: str, chapter: str) -> bool:
        node = self.get_node(char_id)
        if node is None:
            return False
        old_tier = node.tier
        node.tier = new_tier
        node.tier_history.append({
            "chapter": chapter,
            "old_tier": old_tier,
            "new_tier": new_tier,
            "reason": reason,
        })
        return True

    def retire_character(self, char_id: str, reason: str, chapter: str) -> bool:
        node = self.get_node(char_id)
        if node is None:
            return False
        node.lifecycle.status = "retired"
        node.lifecycle.exit_chapter = chapter
        node.lifecycle.exit_reason = reason
        node.lifecycle.dormancy_warning = False
        return True

    def mark_deceased(self, char_id: str, reason: str, chapter: str) -> bool:
        node = self.get_node(char_id)
        if node is None:
            return False
        node.lifecycle.status = "deceased"
        node.lifecycle.exit_chapter = chapter
        node.lifecycle.exit_reason = reason
        node.lifecycle.dormancy_warning = False
        return True

    def update_metrics(self) -> None:
        active = [n for n in self.nodes if n.lifecycle.status == "active"]
        dormant = [n for n in self.nodes if n.lifecycle.status == "active" and n.lifecycle.dormancy_warning]
        deceased = [n for n in self.nodes if n.lifecycle.status == "deceased"]
        self.global_metrics = {
            "total_characters": len(self.nodes),
            "active_count": len(active),
            "dormant_count": len(dormant),
            "deceased_count": len(deceased),
            "characters_needing_attention": self.get_characters_needing_attention(),
        }
