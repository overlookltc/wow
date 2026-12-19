"""Observable regressions for the high-severity review findings."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.memory.vector_store import VectorStore
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


class ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def invoke(self, prompt: str) -> str:
        return self.responses.pop(0) if self.responses else "{}"

    __call__ = invoke


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]
PASS_CHAPTER = [
    '{"branch_type": "conservative"}',
    '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
    '{"consistency_score": 9}',
    '{"scenes": []}',
    "Generated prose for the next chapter.",
    '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 8, "information_density": 8, "thematic_alignment": 8}}',
    '{"overall_verdict": "Pass", "scores": {"theme": 8, "pacing": 8, "character": 8}}',
    '{"cover_image_prompt": "x"}',
]


def test_corrupt_l1_append_does_not_replace_history(tmp_path):
    buf = L1Buffer(tmp_path)
    buf.append_beat_sheet("CH_001", {"a": 1}, {})
    buf.append_beat_sheet("CH_002", {"a": 2}, {})
    buf._beats_path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        buf.append_beat_sheet("CH_003", {"a": 3}, {})
    assert buf._beats_path.read_text(encoding="utf-8") == "not json"


def test_corrupt_timeline_pov_tension_writes_keep_original_bytes(tmp_path):
    (tmp_path / "l2_nusg").mkdir()
    timeline = TimelineEngine(tmp_path)
    timeline.add_event("CH_001", description="old event")
    timeline_path = tmp_path / "l2_nusg" / "Timeline_Engine.json"
    timeline_path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        TimelineEngine(tmp_path).add_event("CH_002", description="new event")
    assert timeline_path.read_text(encoding="utf-8") == "not json"

    pov = POVRegistry(tmp_path)
    pov.register_pov("hero", "CH_001")
    pov.assign_chapter("CH_001", "hero")
    pov_path = tmp_path / "l2_nusg" / "POV_Registry.json"
    pov_path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        POVRegistry(tmp_path).assign_chapter("CH_002", "hero")
    assert pov_path.read_text(encoding="utf-8") == "not json"

    tension = TensionTracker(tmp_path)
    tension.update(8.0, 1)
    tension_path = tmp_path / "l2_nusg" / "Tension_Architecture.json"
    tension_path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        TensionTracker(tmp_path).update(3.0, 2)
    assert tension_path.read_text(encoding="utf-8") == "not json"


def test_missing_vector_meta_does_not_rebuild_index(tmp_path):
    store = VectorStore(tmp_path)
    store.add(["one", "two"])
    (tmp_path / "vectors.meta.json").unlink()
    with pytest.raises(RuntimeError):
        VectorStore(tmp_path)
    assert (tmp_path / "vectors.faiss").exists()
    assert not (tmp_path / "vectors.meta.json").exists()


def test_checkpoint_restore_recovers_interrupted_swap(tmp_path):
    store = L2Store(tmp_path)
    store.init_defaults("p1")
    cp = CheckpointManager(tmp_path)
    cp.save(1)
    live = tmp_path / "l2_nusg"
    tmp_live = tmp_path / "l2_nusg.tmp"
    backup = tmp_path / "l2_nusg.bak"
    live.rename(backup)
    tmp_live.mkdir()
    (tmp_live / "World_Codex.json").write_text('{"payload": {"kept": true}}', encoding="utf-8")
    CheckpointManager(tmp_path).recover_interrupted()
    assert live.exists()
    assert (live / "World_Codex.json").exists()
    assert not tmp_live.exists()


def test_missing_queue_row_does_not_stall_after_chapter_one(tmp_path):
    llm = ScriptedLLM(INIT + PASS_CHAPTER + PASS_CHAPTER)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("queue gap")
    orch.confirm_project(pid, max_chapters_per_day=2)
    db = tmp_path / pid / "novel.db"
    conn = sqlite3.connect(db)
    conn.execute("DELETE FROM publishing_queue")
    conn.commit()
    conn.close()
    sched = TimeSlottedScheduler(tmp_path)
    first = sched.run_cycle(llm)
    assert first["status"] == "generated"
    row = QueueRepository(db).get(pid)
    assert row is not None
    assert row["last_chapter_seq"] == 1
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE publishing_queue SET last_run_at = ?",
        ("2020-01-01T00:00:00+00:00",),
    )
    conn.commit()
    conn.close()
    second = sched.run_cycle(llm)
    assert second["status"] == "generated"
    progress = json.loads((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))["progress"]["current_chapter"]
    assert progress == 2


def test_run_rejects_chapter_seq_that_is_not_next(tmp_path):
    llm = ScriptedLLM(INIT + PASS_CHAPTER)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("seq mismatch")
    orch.confirm_project(pid)
    with pytest.raises(ValueError):
        orch.run_chapter_for_project(pid, 5)
    assert not (tmp_path / pid / "chapters" / "CH_001.md").exists()


def test_cli_run_respects_daily_cap(tmp_path, monkeypatch, capsys):
    llm = ScriptedLLM(INIT + PASS_CHAPTER + PASS_CHAPTER)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("run cap")
    orch.confirm_project(pid, max_chapters_per_day=1)
    result = orch.run_chapter_for_project(pid, 1)
    orch.final_commit(pid, result)
    orch.record_manual_chapter(pid)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: llm)
    monkeypatch.setattr("sys.argv", ["ai-novel", "run", pid, "2"])
    from ai_novel.cli import main
    main()
    captured = capsys.readouterr()
    progress = json.loads((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))["progress"]["current_chapter"]
    assert progress == 1
    assert "daily" in (captured.out + captured.err).lower()
    assert not (tmp_path / pid / "chapters" / "CH_002.md").exists()


def test_empty_prose_and_fallbacks_fail_the_gate():
    empty = evaluate_attempt({
        "n3_character_audit": {},
        "n8_beta_report": {"verdict": "Pass", "scores": {}},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {}},
        "n7_prose": "",
    })
    fallback = evaluate_attempt({
        "n3_character_audit": {},
        "n8_beta_report": {"verdict": "Pass", "scores": {}},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {}},
        "n7_prose": "正文",
        "fallbacks": {"N3": "unparseable output"},
    })
    assert empty["passed"] is False
    assert fallback["passed"] is False


def test_new_character_poll_closes_previous_week(tmp_path, monkeypatch):
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("poll close")
    orch.confirm_project(pid)
    svc = InteractService(tmp_path / pid)
    cands = [
        CharacterCandidate(candidate_id="a", name="A", role="lead", quote="q"),
        CharacterCandidate(candidate_id="b", name="B", role="lead", quote="q"),
    ]
    svc.create_character_poll(pid, "2026-W01", "q1", cands)
    svc.create_character_poll(pid, "2026-W02", "q2", cands)
    statuses = {p.week_label: p.status for p in svc.list_character_polls(pid)}
    assert statuses["2026-W01"] == "closed"
    assert statuses["2026-W02"] == "active"
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.api.server import app
    recent = TestClient(app).get(f"/api/novels/{pid}/polls/recent")
    assert recent.status_code == 200
    assert len(recent.json()["data"]) == 1


def test_cli_rejects_project_ids_outside_workspace(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside_proj"
    workspace.mkdir()
    outside.mkdir()
    (outside / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr("sys.argv", ["ai-novel", "interact", "choices", "../outside_proj"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "invalid" in (captured.out + captured.err).lower() or "Error" in (captured.out + captured.err)
    assert not (outside / "novel.db").exists()


def test_cli_missing_novel_does_not_create_nested_db(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr("sys.argv", ["ai-novel", "interact", "choices", "ghost_novel"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    assert not (workspace / "ghost_novel" / "novel.db").exists()
    assert not (workspace / "ghost_novel" / "ghost_novel" / "novel.db").exists()
    assert not (workspace / "ghost_novel" / "platform.db").exists()
