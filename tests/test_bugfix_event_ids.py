"""Event ids stay unique after the hot events list is shortened."""
from ai_novel.memory.timeline_engine import TimelineEngine
from tests._pg_helpers import create_project


def test_add_event_allocates_above_max_id_after_truncation(pg_pool):
    create_project("p_evt")
    engine = TimelineEngine("p_evt")
    engine.add_event("CH_001", description="one")
    engine.add_event("CH_002", description="two")
    engine.add_event("CH_003", description="three")

    data = engine.load()
    data["events"] = [event for event in data["events"] if event["event_id"] != "EVT_001"]
    engine.save(data)

    new_id = TimelineEngine("p_evt").add_event("CH_004", description="four")
    ids = [event["event_id"] for event in TimelineEngine("p_evt").load()["events"]]
    assert new_id == "EVT_004"
    assert ids.count("EVT_003") == 1
    assert ids.count(new_id) == 1
