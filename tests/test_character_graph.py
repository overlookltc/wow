from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.graph_validator import GraphValidator


class TestCharacterGraph:
    def test_get_or_create_node(self):
        cg = CharacterGraph()
        node = cg.get_or_create_node("CHAR_A", "叶凡", "protagonist")
        assert node.char_id == "CHAR_A"
        assert node.name == "叶凡"
        assert node.type == "protagonist"

        node2 = cg.get_or_create_node("CHAR_A")
        assert node2 is node

    def test_add_appearance(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A", "叶凡")
        cg.get_or_create_node("CHAR_B", "盟友")
        cg.add_appearance("CHAR_A", "CH_001", role="lead", key_action="救人")

        node_a = cg.get_node("CHAR_A")
        assert node_a.lifecycle.last_appearance == "CH_001"
        assert node_a.lifecycle.chapters_since_last == 0

        # CHAR_B should have its dormancy counter incremented
        node_b = cg.get_node("CHAR_B")
        assert node_b.lifecycle.chapters_since_last == 1

    def test_get_active_allies(self):
        cg = CharacterGraph()
        cg.get_or_create_node("PROTAG")
        cg.get_or_create_node("ALLY")
        cg.add_edge("PROTAG", "ALLY", relation_type="ally", direction="friendly")

        allies = cg.get_active_allies("PROTAG")
        assert len(allies) == 1
        assert allies[0].relation_type == "ally"

    def test_get_active_rivals(self):
        cg = CharacterGraph()
        cg.get_or_create_node("PROTAG")
        cg.get_or_create_node("FOE")
        cg.add_edge("PROTAG", "FOE", relation_type="nemesis", direction="hostile")

        rivals = cg.get_active_rivals("PROTAG")
        assert len(rivals) == 1
        assert rivals[0].relation_type == "nemesis"

    def test_get_characters_by_location(self):
        cg = CharacterGraph()
        n = cg.get_or_create_node("CHAR_A")
        n.location = {"current": "长安"}
        cg.get_or_create_node("CHAR_B")
        result = cg.get_characters_by_location("长安")
        assert len(result) == 1
        assert result[0].char_id == "CHAR_A"

    def test_get_characters_by_faction(self):
        cg = CharacterGraph()
        n = cg.get_or_create_node("CHAR_A")
        n.faction_id = "FACTION_WEI"
        result = cg.get_characters_by_faction("FACTION_WEI")
        assert len(result) == 1

    def test_promote_tier(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A", tier="C")
        assert cg.promote_tier("CHAR_A", "B", "救了主角", "CH_015")
        node = cg.get_node("CHAR_A")
        assert node.tier == "B"
        assert len(node.tier_history) == 1

    def test_retire_character(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A")
        assert cg.retire_character("CHAR_A", "退场", "CH_050")
        node = cg.get_node("CHAR_A")
        assert node.lifecycle.status == "retired"
        assert node.lifecycle.exit_chapter == "CH_050"

    def test_mark_deceased(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A")
        cg.mark_deceased("CHAR_A", "战死", "CH_100")
        node = cg.get_node("CHAR_A")
        assert node.lifecycle.status == "deceased"

    def test_dormancy_threshold(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A", tier="A")
        cg.get_or_create_node("CHAR_X", tier="C")
        cg.add_appearance("CHAR_A", "CH_001")
        for i in range(30):
            cg.add_appearance("CHAR_X", f"CH_{i + 2:03d}")
        node = cg.get_node("CHAR_A")
        assert node.lifecycle.chapters_since_last >= 30
        assert node.lifecycle.dormancy_warning

    def test_roundtrip(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A", "叶凡", "protagonist")
        cg.add_edge("CHAR_A", "CHAR_B", relation_type="ally", direction="friendly")
        cg.update_metrics()

        payload = cg.to_payload()
        cg2 = CharacterGraph(payload)
        assert len(cg2.nodes) == 1
        assert len(cg2.edges) == 1
        assert cg2.global_metrics["total_characters"] == 1


class TestGraphValidator:
    def test_sentiment_jump_alert(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A")
        cg.get_or_create_node("CHAR_B")
        edge = cg.add_edge("CHAR_A", "CHAR_B", relation_type="ally", direction="friendly")
        edge.sentiment = {"from_perspective": 0.0, "to_perspective": 0.0}
        v = GraphValidator(cg)
        result = v.check_sentiment_jump(edge.edge_id, -1.0, 0.0)
        assert result["alert"]

    def test_no_alert_for_small_change(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A")
        cg.get_or_create_node("CHAR_B")
        edge = cg.add_edge("CHAR_A", "CHAR_B")
        edge.sentiment = {"from_perspective": 0.0, "to_perspective": 0.0}
        v = GraphValidator(cg)
        result = v.check_sentiment_jump(edge.edge_id, 0.3, 0.2)
        assert not result["alert"]

    def test_orphan_detection(self):
        cg = CharacterGraph()
        cg.get_or_create_node("CHAR_A", char_type="core_supporting")
        cg.get_or_create_node("CHAR_B", char_type="cameo")
        v = GraphValidator(cg)
        orphans = v.check_orphan_nodes()
        assert "CHAR_A" in orphans
        assert "CHAR_B" not in orphans  # cameos are exempt
