"""Breathing time ends once a rest chapter lands."""
from ai_novel.memory.tension_tracker import TensionTracker
from tests._pg_helpers import create_project


def test_breathing_time_clears_when_rest_chapter_arrives(pg_pool):
    create_project("p_tension")
    tracker = TensionTracker("p_tension")
    peaked = None
    for chapter in (1, 2, 3):
        peaked = tracker.update(9, chapter)

    assert peaked is not None
    assert peaked["verdict"] == "FORCE_BREATHE"
    assert peaked["curve"]["breathing_time"] is True

    rested = tracker.update(3, 4)
    assert rested["verdict"] != "REJECT"
    assert rested["curve"]["breathing_time"] is False
    assert tracker.load()["current_curve"]["breathing_time"] is False
