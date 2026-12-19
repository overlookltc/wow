"""Timeline and POV files keep one AMS document schema."""
import json

from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import AMSDocument


def test_init_shaped_timeline_and_pov_keep_payload(tmp_path):
    l2 = L2Store(tmp_path)
    l2.write(AMSDocument(
        agent_id="timeline-engine",
        module_name="Timeline_Engine",
        module_type="L2_GLOBAL_STATE",
        updated_by="init-phase",
        payload={
            "calendar": {
                "era_name": "开元",
                "current_date": "开元 元年",
                "epoch_start": "CH_001",
                "elapsed_absolute": "0年",
            },
            "events": [],
            "time_jumps": [],
            "flashback_registry": [],
        },
    ))
    l2.write(AMSDocument(
        agent_id="pov-registry",
        module_name="POV_Registry",
        module_type="L2_GLOBAL_STATE",
        updated_by="init-phase",
        payload={
            "pov_characters": [{"char_id": "PROTAG", "introduced_pov": "CH_001"}],
            "chapter_assignments": [],
            "balance_rules": {"protagonist_min_ratio": 0.25},
            "cross_pov_consistency": [],
        },
    ))

    TimelineEngine(tmp_path).add_event("CH_002", description="城门遇袭")
    POVRegistry(tmp_path).assign_chapter("CH_002", "PROTAG")

    timeline = l2.read_payload("Timeline_Engine")
    pov = l2.read_payload("POV_Registry")
    assert timeline["calendar"]["era_name"] == "开元"
    assert any(event.get("description") == "城门遇袭" for event in timeline["events"])
    assert any(character.get("char_id") == "PROTAG" for character in pov["pov_characters"])
    assert any(assignment.get("chapter") == "CH_002" for assignment in pov["chapter_assignments"])

    # Archive saves from a fresh instance. The AMS shell must still survive.
    reloaded = TimelineEngine(tmp_path).load()
    reloaded["events"] = [event for event in reloaded["events"] if event.get("description") == "城门遇袭"]
    reloaded["events"].append({"event_id": "EVT_009", "chapter": "CH_009", "description": "归档前再记一笔"})
    TimelineEngine(tmp_path).save(reloaded)
    archived = l2.read_payload("Timeline_Engine")
    assert archived["calendar"]["era_name"] == "开元"
    assert any(event.get("description") == "归档前再记一笔" for event in archived["events"])
    assert any(event.get("description") == "城门遇袭" for event in archived["events"])


def test_bare_timeline_dict_still_loads(tmp_path):
    folder = tmp_path / "l2_nusg"
    folder.mkdir()
    (folder / "Timeline_Engine.json").write_text(json.dumps({
        "calendar": {"era_name": "旧历"},
        "events": [{"event_id": "EVT_001", "chapter": "CH_001"}],
    }), encoding="utf-8")

    loaded = TimelineEngine(tmp_path).load()
    assert loaded["calendar"]["era_name"] == "旧历"
    assert loaded["events"][0]["event_id"] == "EVT_001"
