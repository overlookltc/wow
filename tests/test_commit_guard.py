"""final_commit is all-or-nothing (review task 1)."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.memory.commit_guard import MEMORY_DIRS, CommitGuard
from ai_novel.models import BeatSheet, ChapterState, ChapterSummary, KeyEvent
from ai_novel.orchestrator.app import NovelOrchestrator


class ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def __call__(self, prompt):
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": ["S1"]}',
    '{"protagonist": {"name": "P"}, "supporting": [{"name": "Q"}]}',
]


def _fake_index(self, chapter_id, prose):
    # Stand-in for the real embedding index: mutates l3_rag_index like the real one.
    self.index_dir.mkdir(parents=True, exist_ok=True)
    meta = self.index_dir / "vectors.meta.json"
    rows = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else []
    rows.append({"chapter_id": chapter_id})
    meta.write_text(json.dumps(rows), encoding="utf-8")


@pytest.fixture
def project(tmp_path):
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(INIT))
    pid = orch.init_project("guard novel")
    orch.confirm_project(pid)
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter", _fake_index):
        yield orch, pid, tmp_path / pid


def _result(chapter_id="CH_001", plot_choice=False):
    return {
        "chapter_seq": int(chapter_id.split("_")[-1]),
        "n5_beat_sheet": BeatSheet(chapter_id=chapter_id, structural_role="setup",
                                   has_plot_choice=plot_choice, plot_choice_hint="选?"),
        "n7_prose": "正文内容。",
        "chapter_summary": ChapterSummary(chapter_id=chapter_id, summary_200="摘要",
                                          key_events=[KeyEvent(event_type="battle", outcome="win")]),
        "n3_character_audit": {"new_characters_detected": [{"name": "新人"}]},
        "n4_narrative_decision": {"seeds_to_plant": ["新种子"]},
        "n9_critic_report": {"golden_lines": ["金句"]},
        "n10_cover_output": {},
    }


def _snapshot(project_dir: Path) -> dict[str, str]:
    out = {}
    for name in MEMORY_DIRS:
        d = project_dir / name
        for f in sorted(d.rglob("*")) if d.exists() else []:
            if f.is_file():
                out[str(f.relative_to(project_dir))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def _current_chapter(project_dir: Path) -> int:
    return json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))["progress"].get("current_chapter", 0)


def _summary_ids(project_dir: Path) -> list[str]:
    path = project_dir / "l1_buffer" / "chapter_summaries.json"
    if not path.exists():
        return []
    return [e["chapter_id"] for e in json.loads(path.read_text(encoding="utf-8"))["entries"]]


def test_pov_failure_during_commit_rolls_back_chapter(project):
    orch, pid, pdir = project
    with patch("ai_novel.memory.pov_registry.POVRegistry.assign_chapter", side_effect=RuntimeError("pov down")):
        with pytest.raises(RuntimeError, match="pov down"):
            orch.final_commit(pid, _result())

    assert not (pdir / "chapters" / "CH_001.md").exists()
    assert _current_chapter(pdir) == 0
    assert not (pdir / ".commit_in_progress.json").exists()


def test_exception_mid_commit_rolls_back_everything(project):
    orch, pid, pdir = project
    before = _snapshot(pdir)
    # Fails after L1, L3 and Character_Graph have already been written.
    with patch("ai_novel.memory.seed_manager.SeedManager.increment_dormancy", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            orch.final_commit(pid, _result())

    assert _snapshot(pdir) == before
    assert not (pdir / "chapters" / "CH_001.md").exists()
    assert _current_chapter(pdir) == 0
    assert not (pdir / ".commit_in_progress.json").exists()
    assert not (pdir / ".commit_backup").exists()


def test_retry_after_failed_commit_has_no_duplicates(project):
    orch, pid, pdir = project
    with patch("ai_novel.memory.seed_manager.SeedManager.increment_dormancy", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            orch.final_commit(pid, _result())
    orch.final_commit(pid, _result())

    assert _summary_ids(pdir) == ["CH_001"]
    meta = json.loads((pdir / "l3_rag_index" / "vectors.meta.json").read_text(encoding="utf-8"))
    assert [m["chapter_id"] for m in meta] == ["CH_001"]
    assert _current_chapter(pdir) == 1
    assert (pdir / "chapters" / "CH_001.md").exists()


def test_crash_mid_commit_is_rolled_back_on_next_run(project):
    orch, pid, pdir = project
    before = _snapshot(pdir)
    # Simulate a process killed mid-commit: guard begun, files half-written, no rollback ran.
    CommitGuard(pdir).begin(1)
    (pdir / "l1_buffer").mkdir(exist_ok=True)
    (pdir / "l1_buffer" / "chapter_summaries.json").write_text('{"entries": [{"chapter_id": "CH_001"}]}', encoding="utf-8")
    (pdir / "chapters").mkdir(exist_ok=True)
    (pdir / "chapters" / "CH_001.md").write_text("half", encoding="utf-8")

    orch.llm = ScriptedLLM()  # generation will fail its reviews; we only care about recovery
    orch.run_chapter_for_project(pid, 1)

    assert not (pdir / "chapters" / "CH_001.md").exists()
    assert not CommitGuard(pdir).in_progress
    # Rolled-back L1 has no CH_001 remnants; a fresh empty L1 buffer is recreated after recovery.
    summaries = json.loads((pdir / "l1_buffer" / "chapter_summaries.json").read_text(encoding="utf-8"))
    assert summaries["entries"] == []
    assert json.loads((pdir / "l1_buffer" / "beat_sheet_history.json").read_text(encoding="utf-8")) == {}


def test_crash_after_commit_point_keeps_committed_state(project):
    orch, pid, pdir = project
    orch.final_commit(pid, _result())
    committed = _snapshot(pdir)
    # Marker left behind as if the process died right after writing manifest.json.
    guard = CommitGuard(pdir)
    guard.begin(1)
    assert guard.recover(_current_chapter(pdir)) == "completed"
    assert _snapshot(pdir) == committed
    assert (pdir / "chapters" / "CH_001.md").exists()


def test_rollback_removes_dirs_created_during_commit(tmp_path):
    guard = CommitGuard(tmp_path)
    guard.begin(1)
    (tmp_path / "l3_rag_index").mkdir()
    (tmp_path / "l3_rag_index" / "x").write_text("x")
    guard.rollback()
    assert not (tmp_path / "l3_rag_index").exists()


def test_rollback_with_corrupt_marker_keeps_chapter_file(tmp_path):
    (tmp_path / "l1_buffer").mkdir()
    (tmp_path / "l1_buffer" / "a.json").write_text("orig")
    guard = CommitGuard(tmp_path)
    guard.begin(1)
    (tmp_path / "l1_buffer" / "a.json").write_text("partial")
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "CH_001.md").write_text("?")
    guard.marker.write_text("{corrupt", encoding="utf-8")
    assert guard.recover(0) == "rolled_back"
    assert (tmp_path / "l1_buffer" / "a.json").read_text() == "orig"
    assert (tmp_path / "chapters" / "CH_001.md").exists()


def test_post_commit_failure_does_not_undo_chapter(project):
    orch, pid, pdir = project
    with patch.object(NovelOrchestrator, "_auto_create_interactions", side_effect=RuntimeError("db down")):
        orch.final_commit(pid, _result())
    assert _current_chapter(pdir) == 1
    assert (pdir / "chapters" / "CH_001.md").exists()


def test_auto_create_interactions_is_idempotent(project):
    orch, pid, pdir = project
    from ai_novel.interact.service import InteractService
    state = ChapterState(project_id=pid, chapter_seq=1, n5_beat_sheet=_result(plot_choice=True)["n5_beat_sheet"])
    orch._auto_create_interactions(pid, 1, state)
    orch._auto_create_interactions(pid, 1, state)
    assert len(InteractService(pdir).list_plot_choices(pid)) == 1
