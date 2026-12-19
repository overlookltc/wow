import tempfile
from pathlib import Path

from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.memory.pov_registry import POVRegistry


class TestTimelineEngine:
    def test_add_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            te = TimelineEngine(Path(tmp))
            eid = te.add_event("CH_042", event_type="betrayal_reveal", description="测试事件", characters=["PROTAG"], location="长安")
            assert eid.startswith("EVT_")
            events = te.get_events_since("CH_001")
            assert len(events) >= 1

    def test_add_time_jump(self):
        with tempfile.TemporaryDirectory() as tmp:
            te = TimelineEngine(Path(tmp))
            jid = te.add_time_jump("CH_050", "CH_051", "三年", reason="闭关")
            assert jid.startswith("TJ_")
            data = te.load()
            assert len(data["time_jumps"]) == 1

    def test_add_flashback(self):
        with tempfile.TemporaryDirectory() as tmp:
            te = TimelineEngine(Path(tmp))
            fid = te.add_flashback("CH_042", "贞观元年", "PROTAG", trigger="玉佩", duration="full_chapter")
            assert fid.startswith("FB_")

    def test_store_and_get_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            te = TimelineEngine(Path(tmp))
            te.store_snapshot("CH_008", "贞观元年", {"PROTAG": {"arc_phase": 1}}, {"era": "贞观"}, [])
            snap = te.get_snapshot("CH_008")
            assert snap is not None
            assert snap["characters"]["PROTAG"]["arc_phase"] == 1


class TestPOVRegistry:
    def test_register_pov(self):
        with tempfile.TemporaryDirectory() as tmp:
            pr = POVRegistry(Path(tmp))
            pr.register_pov("CHAR_B", "CH_030", distance="close")
            data = pr.load()
            assert len(data["pov_characters"]) == 1
            assert data["pov_characters"][0]["char_id"] == "CHAR_B"

    def test_assign_chapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            pr = POVRegistry(Path(tmp))
            pr.assign_chapter("CH_001", "PROTAG")
            pov = pr.get_pov_for_chapter("CH_001")
            assert pov == "PROTAG"

    def test_balance_check_initial(self):
        with tempfile.TemporaryDirectory() as tmp:
            pr = POVRegistry(Path(tmp))
            for i in range(5):
                pr.assign_chapter(f"CH_{i + 1:03d}", "PROTAG")
            result = pr.balance_check()
            assert result["protag_ratio"] == 1.0
            assert result["within_limits"]


def test_n4_prompt_documents_flashback_annotation_structure():
    from ai_novel.agents.prompts import get_prompt

    prompt = get_prompt("narrative-designer")
    for field in (
        "flashback_annotation",
        "enabled",
        "target_chapter",
        "story_time",
        "pov_character",
        "trigger",
        "flashback_type",
        "key_revelation",
    ):
        assert f'"{field}"' in prompt


def test_n4_selector_includes_pov_registry_and_timeline_engine():
    from ai_novel.memory.selector import _AGENT_L2_MAP

    assert "POV_Registry" in _AGENT_L2_MAP["narrative-designer"]
    assert "Timeline_Engine" in _AGENT_L2_MAP["narrative-designer"]
