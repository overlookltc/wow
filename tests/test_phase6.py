import tempfile
from pathlib import Path

from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.data_lifecycle import DataLifecycle


class TestTensionTracker:
    def test_update_passes_normal_tension(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt = TensionTracker(Path(tmp))
            result = tt.update(5.0, 5)
            assert result["verdict"] == "PASS" or result["verdict"] == "WARN"

    def test_breathing_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt = TensionTracker(Path(tmp))
            data = tt.load()
            data["current_curve"]["breathing_time"] = True
            tt.save(data)
            result = tt.update(8.0, 10)
            assert result["verdict"] == "REJECT"


class TestDataLifecycle:
    def test_archive_if_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dl = DataLifecycle(Path(tmp))
            entries = [{"chapter": f"CH_{i:03d}"} for i in range(1, 25)]
            hot = dl.archive_if_needed("TestModule", "appearance_log", entries)
            assert len(hot) == 20
            archive = dl.get_full_archive("TestModule", "appearance_log")
            assert len(archive) == 4

    def test_archive_if_needed_below_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            dl = DataLifecycle(Path(tmp))
            entries = [{"chapter": "CH_001"}]
            hot = dl.archive_if_needed("TestModule", "appearance_log", entries)
            assert len(hot) == 1
            assert hot == entries
