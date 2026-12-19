import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

from ai_novel.orchestrator.scheduler import (
    parse_window,
    is_in_window,
    compute_overlap,
    compute_next_scheduled,
    find_free_slots,
    TimeSlottedScheduler,
)
from ai_novel.models import ProjectManifest


# ── window helpers ────────────────────────────────────────────────────


def test_parse_window_simple():
    assert parse_window("02:00-06:00") == (2.0, 6.0)


def test_parse_window_cross_midnight():
    start, end = parse_window("22:00-02:00")
    assert start == 22.0
    assert end == 26.0  # +24 for cross-midnight


def test_parse_window_single_hour():
    assert parse_window("08:30-12:45") == (8.5, 12.75)


def test_is_in_window_inside():
    now = datetime(2026, 4, 30, 3, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, "02:00-06:00") is True


def test_is_in_window_outside():
    now = datetime(2026, 4, 30, 7, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, "02:00-06:00") is False


def test_is_in_window_no_window():
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, None) is True


def test_is_in_window_cross_midnight_early():
    now = datetime(2026, 4, 30, 1, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, "22:00-02:00") is True


def test_is_in_window_cross_midnight_late():
    now = datetime(2026, 4, 29, 23, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, "22:00-02:00") is True


def test_is_in_window_cross_midnight_outside():
    now = datetime(2026, 4, 30, 3, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now, "22:00-02:00") is False


def test_compute_overlap_no_overlap():
    assert compute_overlap((2, 6), (6, 10)) is None


def test_compute_overlap_partial():
    result = compute_overlap((2, 6), (4, 8))
    assert result is not None
    assert "04:00" in result
    assert "06:00" in result
    assert "2h" in result


def test_compute_overlap_contained():
    result = compute_overlap((2, 8), (4, 6))
    assert result is not None
    assert "04:00" in result
    assert "06:00" in result


def test_compute_next_scheduled_no_window():
    now = datetime(2026, 4, 30, 3, 0, 0, tzinfo=timezone.utc)
    result = compute_next_scheduled(now, 24, None)
    assert result == now + timedelta(hours=24)


def test_compute_next_scheduled_inside_window():
    now = datetime(2026, 4, 30, 3, 0, 0, tzinfo=timezone.utc)
    result = compute_next_scheduled(now, 24, "02:00-06:00")
    # candidate = now + 24h = 2026-05-01 03:00, should be inside window
    assert result == now + timedelta(hours=24)


def test_compute_next_scheduled_outside_window_snaps():
    now = datetime(2026, 4, 30, 4, 0, 0, tzinfo=timezone.utc)
    # now + 24h = 2026-05-01 04:00, inside window → fine
    result = compute_next_scheduled(now, 12, "02:00-06:00")
    # now + 12h = 2026-04-30 16:00, outside window → snap to next day 02:00
    expected = datetime(2026, 5, 1, 2, 0, 0, tzinfo=timezone.utc)
    assert result == expected


def test_compute_next_scheduled_cross_midnight():
    now = datetime(2026, 4, 30, 23, 0, 0, tzinfo=timezone.utc)
    result = compute_next_scheduled(now, 24, "22:00-02:00")
    # now + 24h = 2026-05-01 23:00, inside cross-midnight window
    assert result == now + timedelta(hours=24)


def test_find_free_slots_empty():
    slots = find_free_slots([], window_hours=4)
    assert len(slots) > 0


def test_find_free_slots_with_occupied():
    occupied = [(2.0, 6.0), (10.0, 14.0)]
    slots = find_free_slots(occupied, window_hours=4)
    assert len(slots) > 0
    # verify no slot overlaps occupied
    for s, e in slots:
        for o_s, o_e in occupied:
            assert not (s < o_e and e > o_s), f"slot ({s}-{e}) overlaps occupied ({o_s}-{o_e})"


def test_find_free_slots_too_narrow():
    """When there's no room for a 4h window, return empty."""
    occupied = [(0.0, 22.0)]
    slots = find_free_slots(occupied, window_hours=4)
    # 22:00-24:00 = 2h, less than 4h → no slot
    assert len(slots) == 0


# ── TimeSlottedScheduler ──────────────────────────────────────────────


def _make_manifest(project_id: str, status: str = "serializing", window: str | None = None,
                  max_chapters: int = 1, current_chapter: int = 5, frequency_hours: int = 24) -> ProjectManifest:
    return ProjectManifest(
        project_id=project_id,
        status=status,
        title=project_id.replace("_", " ").title(),
        genre="test",
        created_at=datetime.now(timezone.utc),
        schedule={
            "frequency_hours": frequency_hours,
            "preferred_time_window": window,
            "max_chapters_per_day": max_chapters,
        },
        progress={"current_chapter": current_chapter},
    )


def test_discover_projects_empty():
    with tempfile.TemporaryDirectory() as tmp:
        sched = TimeSlottedScheduler(tmp)
        projects = sched.discover_projects()
        assert len(projects) == 0


def test_discover_projects_with_manifests():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid in ("novel_a", "novel_b", "novel_c"):
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        projects = sched.discover_projects()
        assert len(projects) == 3


def test_get_serializing_projects_filters():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, status in [("a", "serializing"), ("b", "init"), ("c", "suspended")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, status=status)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        projects = sched.get_serializing_projects()
        assert len(projects) == 1
        assert projects[0][0].project_id == "a"


def test_get_serializing_projects_sorted_by_window():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("b", "10:00-14:00"), ("a", "02:00-06:00"), ("c", None)]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        projects = sched.get_serializing_projects()
        # windows first, sorted by start; no-window projects last
        ids = [p[0].project_id for p in projects]
        assert ids[0] == "a"  # 02:00
        assert ids[1] == "b"  # 10:00
        assert ids[2] == "c"  # no window


def test_find_active_project_in_window():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", "10:00-14:00")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        from zoneinfo import ZoneInfo
        los_angeles = ZoneInfo("America/Los_Angeles")

        # At 03:00 in the schedule zone, project "a" should be active
        now_a = datetime(2026, 4, 30, 3, 0, 0, tzinfo=los_angeles)
        found = sched.find_active_project(now_a)
        assert found is not None
        assert found[0].project_id == "a"

        # At 11:00 in the schedule zone, project "b" should be active
        now_b = datetime(2026, 4, 30, 11, 0, 0, tzinfo=los_angeles)
        found = sched.find_active_project(now_b)
        assert found is not None
        assert found[0].project_id == "b"


def test_find_active_project_outside_all_windows():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", "10:00-14:00")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)

        # At 07:00, no project's window is active
        now = datetime(2026, 4, 30, 7, 0, 0, tzinfo=timezone.utc)
        found = sched.find_active_project(now)
        assert found is None


def test_find_active_project_no_window_always_active():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", None)]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)

        # At 07:00, "a" is not active but "b" (no window) should be
        now = datetime(2026, 4, 30, 7, 0, 0, tzinfo=timezone.utc)
        found = sched.find_active_project(now)
        assert found is not None
        assert found[0].project_id == "b"


def test_detect_conflicts():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", "10:00-14:00")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)

        # No conflict with non-overlapping window
        conflicts = sched.detect_conflicts("c", "06:00-10:00")
        assert len(conflicts) == 0

        # Conflict with "a"
        conflicts = sched.detect_conflicts("c", "04:00-08:00")
        assert len(conflicts) == 1
        assert conflicts[0]["project_id"] == "a"


def test_detect_conflicts_none_window():
    with tempfile.TemporaryDirectory() as tmp:
        sched = TimeSlottedScheduler(tmp)
        assert sched.detect_conflicts("x", None) == []


def test_detect_conflicts_skips_non_active():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        d = ws / "a"
        d.mkdir()
        m = _make_manifest("a", status="suspended", window="02:00-06:00")
        (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        # suspended project not counted
        conflicts = sched.detect_conflicts("c", "02:00-06:00")
        assert len(conflicts) == 0


def test_suggest_alternatives():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", "10:00-14:00")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        suggestions = sched.suggest_alternatives(window_hours=4)
        assert len(suggestions) > 0
        for s in suggestions:
            assert "-" in s


def test_is_project_daily_complete_under_limit():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        d = ws / "test_proj"
        d.mkdir()
        m = _make_manifest("test_proj", max_chapters=3)
        (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        assert sched.is_project_daily_complete(m) is False  # 0 chapters today


def test_status_table():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        for pid, window in [("a", "02:00-06:00"), ("b", "10:00-14:00")]:
            d = ws / pid
            d.mkdir()
            m = _make_manifest(pid, window=window)
            (d / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")

        sched = TimeSlottedScheduler(tmp)
        table = sched.get_status_table()
        assert "A" in table
        assert "B" in table
        assert "02:00-06:00" in table
        assert "10:00-14:00" in table


def test_is_in_window_boundary():
    """Window start is inclusive, end is exclusive."""
    now_start = datetime(2026, 4, 30, 2, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now_start, "02:00-06:00") is True

    now_end = datetime(2026, 4, 30, 6, 0, 0, tzinfo=timezone.utc)
    assert is_in_window(now_end, "02:00-06:00") is False


def test_compute_next_scheduled_cross_midnight_outside():
    """If candidate falls outside cross-midnight window, snap to next start."""
    now = datetime(2026, 4, 29, 23, 0, 0, tzinfo=timezone.utc)
    # now + 12h = 2026-04-30 11:00, outside "22:00-02:00" → snap to 2026-04-30 22:00
    result = compute_next_scheduled(now, 12, "22:00-02:00")
    expected = datetime(2026, 4, 30, 22, 0, 0, tzinfo=timezone.utc)
    assert result == expected
