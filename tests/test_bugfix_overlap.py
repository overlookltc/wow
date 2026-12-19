"""Cross-midnight windows still report their shared hours."""
from ai_novel.orchestrator.scheduler import compute_overlap, parse_window


def test_cross_midnight_window_overlaps_after_midnight():
    result = compute_overlap(parse_window("22:00-02:00"), parse_window("00:00-04:00"))
    assert result is not None
    assert "00:00-02:00" in result
