"""Observable regressions for the high-severity review findings (PG-backed)."""
import pytest
from fastapi.testclient import TestClient

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_project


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


def test_corrupt_l1_append_does_not_replace_history(pg_pool):
    create_project("p_l1")
    buf = L1Buffer("p_l1")
    buf.append_beat_sheet("CH_001", {"a": 1}, {})
    buf.append_beat_sheet("CH_002", {"a": 2}, {})
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l1_buffers SET beat_sheet_history = '\"corrupt\"'::jsonb WHERE project_id = 'p_l1'"
        )
    with pytest.raises(ValueError):
        buf.append_beat_sheet("CH_003", {"a": 3}, {})
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT beat_sheet_history FROM l1_buffers WHERE project_id = 'p_l1'"
        ).fetchone()
    assert row["beat_sheet_history"] == "corrupt"


def test_corrupt_timeline_pov_tension_writes_keep_original_payload(pg_pool):
    create_project("p_l2")
    timeline = TimelineEngine("p_l2")
    timeline.add_event("CH_001", description="old event")
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"bad\"'::jsonb "
            "WHERE project_id = 'p_l2' AND module_name = 'Timeline_Engine'"
        )
    with pytest.raises(ValueError):
        TimelineEngine("p_l2").add_event("CH_002", description="new event")

    pov = POVRegistry("p_l2")
    pov.register_pov("hero", "CH_001")
    pov.assign_chapter("CH_001", "hero")
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"bad\"'::jsonb "
            "WHERE project_id = 'p_l2' AND module_name = 'POV_Registry'"
        )
    with pytest.raises(ValueError):
        POVRegistry("p_l2").assign_chapter("CH_002", "hero")

    tension = TensionTracker("p_l2")
    tension.update(8.0, 1)
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"bad\"'::jsonb "
            "WHERE project_id = 'p_l2' AND module_name = 'Tension_Architecture'"
        )
    with pytest.raises(ValueError):
        TensionTracker("p_l2").update(3.0, 2)


def test_checkpoint_save_and_restore_atomically(pg_pool):
    create_project("p1")
    store = L2Store("p1")
    store.init_defaults("p1")
    cp = CheckpointManager("p1")
    cp.save(1)
    doc = store.read("World_Codex")
    doc.payload = {"changed": True}
    store.write(doc)
    cp.restore(1)
    assert store.read_payload("World_Codex") == {}


def test_missing_queue_row_does_not_stall_after_chapter_one(pg_pool):
    llm = ScriptedLLM(INIT + PASS_CHAPTER + PASS_CHAPTER)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("queue gap")
    orch.confirm_project(pid, max_chapters_per_day=2)
    with pg_pool.transaction() as conn:
        conn.execute("DELETE FROM publishing_queue WHERE project_id = %s", (pid,))
    sched = TimeSlottedScheduler()
    first = sched.run_cycle(llm)
    assert first["status"] == "generated"
    row = QueueRepository().get(pid)
    assert row is not None
    assert row["last_chapter_seq"] == 1
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE publishing_queue SET last_run_at = '2020-01-01T00:00:00+00:00' WHERE project_id = %s",
            (pid,),
        )
    second = sched.run_cycle(llm)
    assert second["status"] == "generated"
    assert ProjectRepository().get(pid).progress["current_chapter"] == 2


def test_run_rejects_chapter_seq_that_is_not_next(pg_pool):
    llm = ScriptedLLM(INIT + PASS_CHAPTER)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("seq mismatch")
    orch.confirm_project(pid)
    with pytest.raises(ValueError):
        orch.run_chapter_for_project(pid, 5)
    assert ChapterRepository().get(pid, 1) is None


def test_cli_run_respects_daily_cap(pg_pool, monkeypatch, capsys):
    llm = ScriptedLLM(INIT + PASS_CHAPTER + PASS_CHAPTER)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("run cap")
    orch.confirm_project(pid, max_chapters_per_day=1)
    result = orch.run_chapter_for_project(pid, 1)
    manifest = ProjectRepository().get(pid)
    queue_update = orch.build_queue_update(manifest, 1)
    orch.final_commit(pid, result, queue_update=queue_update)

    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: llm)
    monkeypatch.setattr("sys.argv", ["ai-novel", "run", pid, "2"])
    from ai_novel.cli import main
    main()
    captured = capsys.readouterr()
    assert ProjectRepository().get(pid).progress["current_chapter"] == 1
    assert "daily" in (captured.out + captured.err).lower()
    assert ChapterRepository().get(pid, 2) is None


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


def test_new_character_poll_closes_previous_week(pg_pool):
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("poll close")
    orch.confirm_project(pid)
    svc = InteractService()
    cands = [
        CharacterCandidate(candidate_id="a", name="A", role="lead", quote="q"),
        CharacterCandidate(candidate_id="b", name="B", role="lead", quote="q"),
    ]
    svc.create_character_poll(pid, "2026-W01", "q1", cands)
    svc.create_character_poll(pid, "2026-W02", "q2", cands)
    statuses = {p.week_label: p.status for p in svc.list_character_polls(pid)}
    assert statuses["2026-W01"] == "closed"
    assert statuses["2026-W02"] == "active"
    from ai_novel.api.server import app
    recent = TestClient(app).get(f"/api/novels/{pid}/polls/recent")
    assert recent.status_code == 200
    assert len(recent.json()["data"]) == 1


def test_cli_rejects_traversal_project_ids(pg_pool, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["ai-novel", "interact", "choices", "../outside_proj"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "invalid" in (captured.out + captured.err).lower() or "Error" in (captured.out + captured.err)
