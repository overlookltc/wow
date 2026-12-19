"""Event ids stay unique after the hot events list is shortened."""
from ai_novel.memory.timeline_engine import TimelineEngine


def test_add_event_allocates_above_max_id_after_truncation(tmp_path):
    engine = TimelineEngine(tmp_path)
    engine.add_event("CH_001", description="one")
    engine.add_event("CH_002", description="two")
    engine.add_event("CH_003", description="three")

    data = engine.load()
    data["events"] = [event for event in data["events"] if event["event_id"] != "EVT_001"]
    engine.save(data)

    new_id = TimelineEngine(tmp_path).add_event("CH_004", description="four")
    ids = [event["event_id"] for event in TimelineEngine(tmp_path).load()["events"]]
    assert new_id == "EVT_004"
    assert ids.count("EVT_003") == 1
    assert ids.count(new_id) == 1
