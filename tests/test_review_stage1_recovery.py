"""Stage 1 regression tests: crash recovery, storage fail-closed, commit idempotency."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import faiss
import numpy as np
import pytest

from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.commit_guard import CommitGuard
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store, read_ams_envelope
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.memory.vector_store import VectorStore
from ai_novel.models import BeatSheet, ChapterSummary, KeyEvent
from ai_novel.orchestrator.app import NovelOrchestrator


def _write_manifest(
    project_dir: Path,
    project_id: str,
    *,
    status: str = "serializing",
    current_chapter: int = 0,
) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "project_id": project_id,
        "status": status,
        "title": f"Title-{project_id}",
        "genre": "fantasy",
        "synopsis": "test",
        "tags": ["test"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schedule": {
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        "progress": {"current_chapter": current_chapter, "total_published_words": 0},
        "quality_gate": {},
    }
    (project_dir / "manifest.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _project(tmp_path: Path, project_id: str = "proj", *, status: str = "serializing", current_chapter: int = 0) -> Path:
    project_dir = tmp_path / "workspace" / project_id
    _write_manifest(project_dir, project_id, status=status, current_chapter=current_chapter)
    L2Store(project_dir).init_defaults(project_id)
    return project_dir


def _chapter_result(chapter_seq: int, *, prose: str | None = None) -> dict[str, Any]:
    if prose is None:
        prose = f"第{chapter_seq}章正文内容足够长，用于通过正文长度阈值。" * 6
    beat = BeatSheet(
        chapter_id=f"CH_{chapter_seq:03d}",
        chapter_title=f"第{chapter_seq}章",
        structural_role="SETUP",
        tension_profile={"chapter_average": 4},
    )
    return {
        "chapter_seq": chapter_seq,
        "n5_beat_sheet": beat,
        "n7_prose": prose,
        "chapter_summary": ChapterSummary(
            chapter_id=f"CH_{chapter_seq:03d}",
            title=f"第{chapter_seq}章",
            summary_200=f"第{chapter_seq}章摘要",
            key_events=[
                KeyEvent(
                    event_type="battle",
                    characters_involved=["林风"],
                    location="古镇",
                    outcome=f"第{chapter_seq}章发生战斗",
                )
            ],
        ),
        "n3_character_audit": {"consistency_score": 8, "veto_power_exercised": False, "character_states": {}},
        "n4_narrative_decision": {},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {"thematic_alignment": 8}},
        "n10_cover_output": {},
    }


def _orch(tmp_path: Path) -> NovelOrchestrator:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return NovelOrchestrator(workspace, llm=lambda _prompt: "{}")


# ── P0-01 / C-01: recovery order and partial .tmp handling ──────────────────


def test_run_chapter_recovers_checkpoint_before_constructing_l2(tmp_path):
    project_dir = _project(tmp_path, "p_c01")
    live = project_dir / "l2_nusg"
    bak = project_dir / "l2_nusg.bak"
    tmp = project_dir / "l2_nusg.tmp"
    shutil.copytree(live, tmp)
    live.rename(bak)
    assert not live.exists()

    class _Stop(RuntimeError):
        pass

    with patch("ai_novel.orchestrator.app.build_chapter_factory", side_effect=_Stop):
        with pytest.raises(_Stop):
            _orch(tmp_path).run_chapter_for_project("p_c01", 1)

    assert live.is_dir()
    assert len(list(live.glob("*.json"))) == 12
    assert not bak.exists()
    assert not tmp.exists()


def test_partial_tmp_is_never_promoted_to_live(tmp_path):
    project_dir = tmp_path / "p_c01b"
    L2Store(project_dir).init_defaults("p_c01b")
    cp = CheckpointManager(project_dir)
    cp.save(1)
    shutil.rmtree(project_dir / "l2_nusg")
    assert not (project_dir / "l2_nusg").exists()

    def _partial_copytree(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        dst_path = Path(dst)
        dst_path.mkdir(parents=True, exist_ok=True)
        (dst_path / "PARTIAL_CORRUPT.json").write_text("{truncated", encoding="utf-8")
        raise OSError("simulated disk full mid-copytree")

    with patch("ai_novel.memory.checkpoint.shutil.copytree", side_effect=_partial_copytree):
        with pytest.raises(RuntimeError):
            cp.restore(1)

    live = project_dir / "l2_nusg"
    tmp = project_dir / "l2_nusg.tmp"
    assert not tmp.exists()
    if live.exists():
        assert not (live / "PARTIAL_CORRUPT.json").exists()
        assert list(live.iterdir()) == []


def test_recover_interrupted_restores_backup_when_live_is_empty(tmp_path):
    project_dir = tmp_path / "p_c01c"
    L2Store(project_dir).init_defaults("p_c01c")
    live = project_dir / "l2_nusg"
    bak = project_dir / "l2_nusg.bak"
    shutil.copytree(live, bak)
    shutil.rmtree(live)
    live.mkdir()
    assert list(live.iterdir()) == []

    CheckpointManager(project_dir).recover_interrupted()

    assert len(list(live.glob("*.json"))) == 12
    assert not bak.exists()


def test_recover_interrupted_discards_partial_tmp_and_restores_backup(tmp_path):
    project_dir = tmp_path / "p_c01d"
    L2Store(project_dir).init_defaults("p_c01d")
    live = project_dir / "l2_nusg"
    bak = project_dir / "l2_nusg.bak"
    tmp = project_dir / "l2_nusg.tmp"
    shutil.copytree(live, bak)
    tmp.mkdir()
    (tmp / "PARTIAL_CORRUPT.json").write_text("{truncated", encoding="utf-8")
    shutil.rmtree(live)

    CheckpointManager(project_dir).recover_interrupted()

    assert len(list(live.glob("*.json"))) == 12
    assert not (live / "PARTIAL_CORRUPT.json").exists()
    assert not tmp.exists()
    assert not bak.exists()


# ── P0-02 / C-02: CommitGuard recovery before L1/L3 + vector atomicity ──────


@pytest.mark.parametrize("torn_mode", ["missing_meta", "count_mismatch"])
def test_run_chapter_recovers_torn_faiss_before_l3_construction(tmp_path, torn_mode):
    pid = f"p_c02_{torn_mode}"
    project_dir = _project(tmp_path, pid, current_chapter=1)
    l3 = L3Builder(project_dir)
    l3.index_chapter("CH_001", "第一章正文内容足够长以通过二十字符过滤阈值。" * 3)
    guard = CommitGuard(project_dir)
    guard.begin(2)
    index_dir = project_dir / "l3_rag_index"
    if torn_mode == "missing_meta":
        (index_dir / "vectors.meta.json").unlink()
    else:
        idx2 = faiss.IndexFlatIP(64)
        idx2.add(np.ones((2, 64), dtype=np.float32))
        faiss.write_index(idx2, str(index_dir / "vectors.faiss"))

    class _Stop(RuntimeError):
        pass

    with patch("ai_novel.orchestrator.app.build_chapter_factory", side_effect=_Stop):
        with pytest.raises(_Stop):
            _orch(tmp_path).run_chapter_for_project(pid, 2)

    assert not guard.in_progress
    fresh = L3Builder(project_dir)
    assert fresh.count() == 1
    assert [m.get("chapter_id") for m in fresh._store._metadata] == ["CH_001"]


def test_run_chapter_does_not_load_rolled_back_vectors_into_ram(tmp_path):
    project_dir = _project(tmp_path, "p_c02b", current_chapter=1)
    l3 = L3Builder(project_dir)
    l3.index_chapter("CH_001", "第一章正文内容足够长以通过二十字符过滤阈值。" * 3)
    guard = CommitGuard(project_dir)
    guard.begin(2)
    l3.index_chapter("CH_002", "第二章未提交的幽灵正文内容足够长以通过阈值。" * 3)
    assert l3.count() == 2

    captured: dict[str, Any] = {}
    original = __import__("ai_novel.orchestrator.app", fromlist=["build_chapter_factory"]).build_chapter_factory

    class _Stop(RuntimeError):
        pass

    def _capture(llm: Any, l2_store: Any, l1_buffer: Any, l3_builder: Any) -> Any:
        captured["ram_chapters"] = [m.get("chapter_id") for m in l3_builder._store._metadata]
        captured["disk_chapters"] = [m.get("chapter_id") for m in L3Builder(project_dir)._store._metadata]
        raise _Stop()

    with patch("ai_novel.orchestrator.app.build_chapter_factory", side_effect=_capture):
        with pytest.raises(_Stop):
            _orch(tmp_path).run_chapter_for_project("p_c02b", 2)

    assert original is not None
    assert captured == {"ram_chapters": ["CH_001"], "disk_chapters": ["CH_001"]}
    assert not guard.in_progress


def test_first_chapter_recovery_does_not_remove_fresh_l1_buffer(tmp_path):
    project_dir = _project(tmp_path, "p_c02c", current_chapter=0)
    assert not (project_dir / "l1_buffer").exists()
    guard = CommitGuard(project_dir)
    guard.begin(1)
    (project_dir / "l1_buffer").mkdir()
    (project_dir / "l1_buffer" / "beat_sheet_history.json").write_text(
        '{"entries": [{"chapter_id": "CH_001"}]}', encoding="utf-8"
    )

    captured: dict[str, Any] = {}

    class _Stop(RuntimeError):
        pass

    def _check_l1(llm: Any, l2_store: Any, l1_buffer: Any, l3_builder: Any) -> Any:
        captured["beats"] = l1_buffer.get_recent_beat_sheets()
        captured["l1_exists"] = l1_buffer.buffer_dir.is_dir()
        raise _Stop()

    with patch("ai_novel.orchestrator.app.build_chapter_factory", side_effect=_check_l1):
        with pytest.raises(_Stop):
            _orch(tmp_path).run_chapter_for_project("p_c02c", 1)

    assert captured == {"beats": [], "l1_exists": True}
    assert not guard.in_progress


def test_vector_store_add_failure_preserves_memory_and_caller_metadata(tmp_path, monkeypatch):
    index_dir = tmp_path / "l3_rag_index"
    store = VectorStore(index_dir)
    ids = store.add(["first entry"], [{"tag": "original"}])
    assert ids == [0]

    caller_meta = {"tag": "caller"}
    original_write = faiss.write_index

    def _boom(index: Any, path: str) -> None:
        raise OSError("simulated faiss write failure")

    monkeypatch.setattr("ai_novel.memory.vector_store.faiss.write_index", _boom)
    with pytest.raises(OSError):
        store.add(["second entry"], [caller_meta])

    monkeypatch.setattr("ai_novel.memory.vector_store.faiss.write_index", original_write)
    assert caller_meta == {"tag": "caller"}
    assert store.count() == 1
    reloaded = VectorStore(index_dir)
    assert reloaded.count() == 1
    assert reloaded.search("first entry")[0]["tag"] == "original"
    assert not list(index_dir.glob("*.tmp"))


def test_vector_store_delete_failure_preserves_memory_and_disk(tmp_path, monkeypatch):
    index_dir = tmp_path / "l3_rag_index"
    store = VectorStore(index_dir)
    ids = store.add(["keep", "delete"])
    assert store.count() == 2

    original_write = faiss.write_index

    def _boom(index: Any, path: str) -> None:
        raise OSError("simulated faiss write failure")

    monkeypatch.setattr("ai_novel.memory.vector_store.faiss.write_index", _boom)
    with pytest.raises(OSError):
        store.delete_by_ids([ids[1]])

    monkeypatch.setattr("ai_novel.memory.vector_store.faiss.write_index", original_write)
    assert store.count() == 2
    remaining = store.search("keep")
    assert remaining and remaining[0]["text"] == "keep"
    assert VectorStore(index_dir).count() == 2
    assert not list(index_dir.glob("*.tmp"))


# ── P0-05 / C-05: final_commit guards ───────────────────────────────────────


def test_final_commit_rejects_duplicate_chapter_and_wrong_sequence(tmp_path):
    project_dir = _project(tmp_path, "p_c05")
    orch = _orch(tmp_path)
    result = _chapter_result(1)

    orch.final_commit("p_c05", result)
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["progress"]["current_chapter"] == 1
    ch1_before = (project_dir / "chapters" / "CH_001.md").read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        orch.final_commit("p_c05", result)
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["progress"]["current_chapter"] == 1
    assert not (project_dir / "chapters" / "CH_002.md").exists()
    assert (project_dir / "chapters" / "CH_001.md").read_text(encoding="utf-8") == ch1_before

    project_bad_seq = _project(tmp_path, "p_c05_bad_seq")
    with pytest.raises(ValueError):
        orch.final_commit("p_c05_bad_seq", _chapter_result(2))
    assert not (project_bad_seq / "chapters").exists()
    assert json.loads((project_bad_seq / "manifest.json").read_text(encoding="utf-8"))["progress"]["current_chapter"] == 0


@pytest.mark.parametrize("status", ["suspended", "init", "completed"])
def test_final_commit_rejects_non_serializing_project(tmp_path, status):
    pid = f"p_c05_{status}"
    project_dir = _project(tmp_path, pid, status=status)
    with pytest.raises(ValueError):
        _orch(tmp_path).final_commit(pid, _chapter_result(1))
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == status
    assert manifest["progress"]["current_chapter"] == 0
    assert not (project_dir / "chapters").exists()


def test_final_commit_rejects_empty_prose(tmp_path):
    project_dir = _project(tmp_path, "p_c05_empty")
    with pytest.raises(ValueError):
        _orch(tmp_path).final_commit("p_c05_empty", _chapter_result(1, prose="   "))
    assert not (project_dir / "chapters").exists()


# ── P0-07 / C-07: L2 read fail-closed ───────────────────────────────────────


def test_l2_read_missing_returns_none_but_corrupt_raises(tmp_path):
    project_dir = tmp_path / "p_c07a"
    store = L2Store(project_dir)
    store.init_defaults("p_c07a")
    assert store.read("Does_Not_Exist") is None

    (project_dir / "l2_nusg" / "Story_Graph.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError):
        store.read("Story_Graph")
    with pytest.raises(ValueError):
        store.read_payload("Story_Graph")

    (project_dir / "l2_nusg" / "Timeline_Engine.json").write_text(
        json.dumps({"ams_version": "1.0", "module_name": "Timeline_Engine", "payload": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        store.read("Timeline_Engine")


def test_read_ams_envelope_fails_closed_and_timeline_save_preserves_corrupt_file(tmp_path):
    project_dir = tmp_path / "p_c07b"
    l2 = L2Store(project_dir)
    l2.init_defaults("p_c07b")
    tl_path = project_dir / "l2_nusg" / "Timeline_Engine.json"
    corrupt = '{"ams_version": "1.0", "module_name": "Timeline_Engine", "payload": {CORRUPT'
    tl_path.write_text(corrupt, encoding="utf-8")

    with pytest.raises(ValueError):
        read_ams_envelope(tl_path)
    with pytest.raises(ValueError):
        TimelineEngine(project_dir).save(
            {"calendar": {}, "events": [{"event_id": "EVT_001"}], "time_jumps": [], "flashback_registry": []}
        )
    assert tl_path.read_text(encoding="utf-8") == corrupt

    bad_structure = json.dumps(
        {"ams_version": "1.0", "module_name": "Timeline_Engine", "payload": "not-a-dict"}
    )
    tl_path.write_text(bad_structure, encoding="utf-8")
    with pytest.raises(ValueError):
        read_ams_envelope(tl_path)

    pov_path = project_dir / "l2_nusg" / "POV_Registry.json"
    pov_corrupt = "{not json"
    pov_path.write_text(pov_corrupt, encoding="utf-8")
    with pytest.raises(ValueError):
        POVRegistry(project_dir).save({"pov_characters": [], "chapter_assignments": []})
    assert pov_path.read_text(encoding="utf-8") == pov_corrupt


# ── P1-09 / C-16: commit atomicity for compressor/lifecycle + freshness ─────


def test_compressor_save_failure_rolls_back_commit(tmp_path, monkeypatch):
    pid = "p_c16"
    project_dir = _project(tmp_path, pid)
    orch = _orch(tmp_path)
    orch.final_commit(pid, _chapter_result(1))
    assert json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))["progress"]["current_chapter"] == 1

    def _boom(self: Any) -> None:
        raise OSError("simulated compressed_history write failure")

    monkeypatch.setattr(L1Compressor, "save", _boom)
    with pytest.raises(OSError):
        orch.final_commit(pid, _chapter_result(2))

    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["progress"]["current_chapter"] == 1
    assert not (project_dir / "chapters" / "CH_002.md").exists()
    assert not (project_dir / ".commit_in_progress.json").exists()
    summaries = json.loads(
        (project_dir / "l1_buffer" / "chapter_summaries.json").read_text(encoding="utf-8")
    )["entries"]
    assert [e["chapter_id"] for e in summaries] == ["CH_001"]
    loaded = L1Compressor(project_dir).load()
    assert [e["chapter_id"] for e in loaded["level0_full"]] == ["CH_001"]


def test_data_lifecycle_failure_rolls_back_commit(tmp_path, monkeypatch):
    pid = "p_c16_dl"
    project_dir = _project(tmp_path, pid)
    orch = _orch(tmp_path)

    from ai_novel.memory.data_lifecycle import DataLifecycle

    def _boom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise OSError("simulated archive write failure")

    monkeypatch.setattr(DataLifecycle, "archive_if_needed", _boom)
    with pytest.raises(OSError):
        orch.final_commit(pid, _chapter_result(1))

    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["progress"]["current_chapter"] == 0
    assert not (project_dir / "chapters" / "CH_001.md").exists()
    assert not (project_dir / ".commit_in_progress.json").exists()


def test_l1_compressor_load_recomputes_stale_cache(tmp_path):
    project_dir = tmp_path / "p_c16_stale"
    l2 = L2Store(project_dir)
    l2.init_defaults("p_c16_stale")
    buffer = L1Buffer(project_dir)
    compressor = L1Compressor(project_dir)
    buffer.append_chapter_summary(
        ChapterSummary(chapter_id="CH_001", title="一", summary_200="一摘要")
    )
    compressor.save()
    assert [e["chapter_id"] for e in compressor.load()["level0_full"]] == ["CH_001"]

    buffer.append_chapter_summary(
        ChapterSummary(chapter_id="CH_002", title="二", summary_200="二摘要")
    )
    fresh = L1Compressor(project_dir).load()
    assert [e["chapter_id"] for e in fresh["level0_full"]] == ["CH_001", "CH_002"]


# ── S5-11: non-dict marker safety ───────────────────────────────────────────


@pytest.mark.parametrize("marker_text", ["null", "[]", '"oops"', '{"chapter_seq": null}'])
def test_commit_guard_handles_invalid_marker_and_cleans_up(tmp_path, marker_text):
    project_dir = tmp_path / "p_s5_11"
    project_dir.mkdir()
    l1 = project_dir / "l1_buffer"
    l1.mkdir()
    (l1 / "beat_sheet_history.json").write_text("original", encoding="utf-8")
    guard = CommitGuard(project_dir)
    guard.begin(1)
    (l1 / "beat_sheet_history.json").write_text("partial", encoding="utf-8")
    guard.marker.write_text(marker_text, encoding="utf-8")

    result = guard.recover(0)

    assert result == "rolled_back"
    assert (l1 / "beat_sheet_history.json").read_text(encoding="utf-8") == "original"
    assert not guard.marker.exists()
    assert not guard.backup_dir.exists()
    guard.rollback()  # no marker: must be a no-op, not an AttributeError


def test_commit_guard_invalid_marker_without_backup_preserves_live_data(tmp_path):
    project_dir = tmp_path / "p_s5_11_nobackup"
    l1 = project_dir / "l1_buffer"
    l1.mkdir(parents=True)
    (l1 / "beat_sheet_history.json").write_text("valuable", encoding="utf-8")
    guard = CommitGuard(project_dir)
    guard.marker.write_text("null", encoding="utf-8")

    assert guard.recover(0) == "rolled_back"
    assert (l1 / "beat_sheet_history.json").read_text(encoding="utf-8") == "valuable"
    assert not guard.marker.exists()


def test_commit_guard_begin_writes_atomic_json_marker(tmp_path):
    project_dir = tmp_path / "p_s5_11_begin"
    project_dir.mkdir()
    guard = CommitGuard(project_dir)
    guard.begin(1)
    payload = json.loads(guard.marker.read_text(encoding="utf-8"))
    assert payload["chapter_seq"] == 1
    assert payload["dirs_existed"] == []
    assert payload["chapter_file_existed"] is False
    guard.complete()
    assert not guard.marker.exists()
