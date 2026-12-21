"""Observable regressions for the remaining review findings (PG-backed)."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.data_lifecycle import DataLifecycle
from ai_novel.orchestrator.app import NovelOrchestrator, evaluate_attempt
from ai_novel.orchestrator.scheduler import parse_window
from tests._pg_helpers import create_chapter, create_project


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
FAIL_CHAPTER = [
    '{"branch_type": "conservative"}',
    '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
    '{"consistency_score": 9}',
    '{"scenes": []}',
    "Generated prose for the next chapter.",
    '{"verdict": "Reject", "scores": {"logic_consistency": 3, "plot_progression": 3, "pacing_hook": 3, "information_density": 3, "thematic_alignment": 3}}',
    '{"overall_verdict": "Reject", "scores": {"theme": 3, "pacing": 3, "character": 3}}',
    '{"cover_image_prompt": "x"}',
]


def test_circuit_breaker_keeps_title_changes_made_during_generation(pg_pool):
    llm = ScriptedLLM(INIT + FAIL_CHAPTER * 3)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("breaker stale")
    orch.confirm_project(pid)

    class MutatingLLM:
        def __call__(self, prompt: str) -> str:
            ProjectRepository().update_title(pid, "CHANGED_DURING_GEN")
            return llm(prompt)

        def invoke(self, prompt: str) -> str:
            return self(prompt)

    orch.llm = MutatingLLM()
    orch.run_chapter_for_project(pid, 1)
    after = ProjectRepository().get(pid)
    assert after is not None
    assert after.status == "suspended"
    assert after.title == "CHANGED_DURING_GEN"


def test_confirm_rejects_invalid_window_and_missing_project(pg_pool, monkeypatch, capsys):
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("window night")
    from ai_novel.cli import main

    monkeypatch.setattr("sys.argv", ["ai-novel", "confirm", pid, "--window", "night"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    night = capsys.readouterr()
    assert "Traceback" not in (night.out + night.err)
    assert "Error" in (night.out + night.err) or "Invalid" in (night.out + night.err)
    assert ProjectRepository().get(pid).status == "init"

    monkeypatch.setattr("sys.argv", ["ai-novel", "confirm", "no_such_novel"])
    with pytest.raises(SystemExit) as missing_exit:
        main()
    assert missing_exit.value.code == 1
    missing = capsys.readouterr()
    assert "Traceback" not in (missing.out + missing.err)
    assert "not found" in (missing.out + missing.err).lower() or "Error" in (missing.out + missing.err)


def test_parse_window_rejects_impossible_clock_times():
    with pytest.raises(ValueError):
        parse_window("25:00-26:00")
    with pytest.raises(ValueError):
        parse_window("night")


def test_unconfirmed_project_cannot_generate(pg_pool):
    llm = ScriptedLLM(INIT + PASS_CHAPTER)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("init run")
    with pytest.raises(ValueError):
        orch.run_chapter_for_project(pid, 1)
    assert ChapterRepository().get(pid, 1) is None
    assert ProjectRepository().get(pid).status == "init"


def test_maintain_one_novel_leaves_the_other_choice_active(pg_pool, monkeypatch):
    llm = ScriptedLLM(INIT + INIT)
    orch = NovelOrchestrator(llm)
    first = orch.init_project("aaa novel")
    second = orch.init_project("bbb novel")
    orch.confirm_project(first)
    orch.confirm_project(second)
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    svc = InteractService()
    for pid, title in ((first, "A"), (second, "B")):
        svc.create_plot_choice(
            project_id=pid,
            chapter_seq=1,
            chapter_title=title,
            question="go?",
            description="",
            options=[
                PlotOption(option_id="a", label="A", title="A", description="", hint=""),
                PlotOption(option_id="b", label="B", title="B", description="", hint=""),
            ],
            deadline=past,
        )
    monkeypatch.setattr("sys.argv", ["ai-novel", "maintain", first])
    from ai_novel.cli import main
    main()
    assert svc.list_plot_choices(first)[0].status == "resolved"
    assert svc.list_plot_choices(second)[0].status == "active"


def test_chapter_routes_agree_on_empty_and_missing_chapters(pg_pool):
    create_project("empty_novel", status="serializing", title="E", genre="g")
    create_project("bad_count", status="serializing", title="B", genre="g", progress={"current_chapter": 1})
    create_chapter("bad_count", seq=1, title="C1", content="body", word_count=4)
    from ai_novel.api.server import app
    client = TestClient(app, raise_server_exceptions=False)
    listed = client.get("/api/novels/empty_novel/chapters")
    latest = client.get("/api/novels/empty_novel/chapters/latest")
    sneaky = client.get("/api/novels/hidden_novel/chapters/1")
    counted = client.get("/api/novels/bad_count/chapters/1")
    assert listed.status_code == 200
    assert latest.status_code == 404
    assert latest.json()["detail"] != "Novel not found"
    assert sneaky.status_code == 404
    assert counted.status_code == 200
    assert counted.json()["data"]["word_count"] == 4


def test_progress_write_requires_the_user_token(pg_pool):
    create_project("p1", progress={"current_chapter": 10})
    from ai_novel.api.server import app
    client = TestClient(app)
    created = client.post("/api/users")
    user_id = created.json()["data"]["user_id"]
    token = created.json()["data"]["api_token"]
    spoof = client.post(f"/api/users/{user_id}/progress", json={"project_id": "p1", "chapter_seq": 9})
    ok = client.post(
        f"/api/users/{user_id}/progress",
        json={"project_id": "p1", "chapter_seq": 9},
        headers={"X-User-Token": token},
    )
    stolen = client.get(f"/api/users/{user_id}/progress/p1")
    assert spoof.status_code == 401
    assert ok.status_code == 200
    assert stolen.status_code == 401


def test_l3_index_failure_rolls_back_commit(pg_pool):
    llm = ScriptedLLM(INIT + PASS_CHAPTER)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("l3 fail")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter", side_effect=RuntimeError("index boom")):
        with pytest.raises(RuntimeError):
            orch.final_commit(pid, result)
    assert ChapterRepository().get(pid, 1) is None
    assert ProjectRepository().get(pid).progress.get("current_chapter", 0) == 0


def test_archive_retry_does_not_duplicate_cold_entries(pg_pool):
    create_project("p_arch")
    life = DataLifecycle("p_arch")
    entries = [{"chapter_id": f"CH_{i:03d}", "n": i} for i in range(55)]
    life.archive_if_needed("Timeline_Engine", "events", entries)
    first = life.get_full_archive("Timeline_Engine", "events")
    life.archive_if_needed("Timeline_Engine", "events", entries)
    second = life.get_full_archive("Timeline_Engine", "events")
    assert len(first) == 5
    assert second == first


def test_upsert_does_not_clear_running_status(pg_pool):
    create_project("p1")
    repo = QueueRepository()
    repo.upsert("p1", datetime.now(timezone.utc))
    repo.set_running("p1")
    repo.upsert("p1", datetime.now(timezone.utc))
    assert repo.get("p1")["status"] == "running"


def test_expired_choice_is_not_returned_as_current(pg_pool):
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("expired choice")
    orch.confirm_project(pid)
    InteractService().create_plot_choice(
        project_id=pid,
        chapter_seq=1,
        chapter_title="A",
        question="go?",
        description="",
        options=[
            PlotOption(option_id="a", label="A", title="A", description="", hint=""),
            PlotOption(option_id="b", label="B", title="B", description="", hint=""),
        ],
        deadline=datetime.now(timezone.utc) - timedelta(hours=1),
    )
    from ai_novel.api.server import app
    current = TestClient(app).get(f"/api/novels/{pid}/choices/current")
    assert current.status_code == 200
    assert current.json()["data"] is None


def test_run_cycle_error_exits_nonzero(pg_pool, monkeypatch):
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: ScriptedLLM())
    monkeypatch.setattr(
        "ai_novel.orchestrator.scheduler.TimeSlottedScheduler.run_cycle",
        lambda self, llm: {"status": "error", "message": "boom"},
    )
    monkeypatch.setattr("sys.argv", ["ai-novel", "run-cycle"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1


def test_qa_thresholds_reject_scores_below_init_minimums():
    outcome = evaluate_attempt(
        {
            "n3_character_audit": {},
            "n8_beta_report": {
                "verdict": "Pass",
                "scores": {
                    "logic_consistency": 6,
                    "plot_progression": 6,
                    "pacing_hook": 6,
                    "information_density": 6,
                    "thematic_alignment": 6,
                },
            },
            "n9_critic_report": {"overall_verdict": "Pass", "scores": {"theme": 8, "pacing": 8, "character": 8}},
            "n7_prose": "正文",
        },
        thresholds={
            "logic_consistency_min": 7,
            "plot_progression_min": 7,
            "pacing_hook_min": 6,
            "information_density_min": 6,
            "thematic_alignment_min": 6,
        },
    )
    assert outcome["passed"] is False
