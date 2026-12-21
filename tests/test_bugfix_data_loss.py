"""Regressions for the five ways a later run destroys or skips published work."""
from datetime import date, datetime, timezone

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator, ProjectAlreadyExists
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_chapter


class FakeLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= len(self.responses):
            return self.responses[self.calls - 1]
        return "{}"

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def _manifest(project_id: str, **kwargs) -> ProjectManifest:
    data = dict(
        project_id=project_id,
        status="serializing",
        title="旧题",
        genre="奇幻",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": 5, "total_published_words": 1000},
    )
    data.update(kwargs)
    return ProjectManifest(**data)


def _seed_project(manifest: ProjectManifest) -> ProjectManifest:
    created = ProjectRepository().create(manifest)
    L2Store(manifest.project_id).init_defaults(manifest.project_id)
    return created


def test_reinit_keeps_existing_progress_and_world(pg_pool):
    _seed_project(_manifest("kept_novel", progress={"current_chapter": 4}))
    store = L2Store("kept_novel")
    doc = store.read("World_Codex")
    doc.payload = {"setting": "雨城"}
    store.write(doc)

    with pytest.raises(ProjectAlreadyExists):
        NovelOrchestrator(llm=FakeLLM()).init_project("kept_novel")

    saved = ProjectRepository().get("kept_novel")
    assert saved is not None and saved.progress["current_chapter"] == 4
    assert store.read_payload("World_Codex")["setting"] == "雨城"


def test_config_keeps_progress_committed_concurrently(pg_pool, monkeypatch):
    _seed_project(_manifest("novel_a"))
    repo = ProjectRepository()
    original_get = ProjectRepository.get
    bumped = {"done": False}

    def wrapped(self, project_id, conn=None):
        result = original_get(self, project_id, conn=conn)
        if project_id == "novel_a" and not bumped["done"]:
            bumped["done"] = True
            with pg_pool.transaction() as tx:
                tx.execute(
                    "UPDATE projects SET progress = jsonb_set(progress, '{current_chapter}', '6'::jsonb) "
                    "WHERE project_id = 'novel_a'"
                )
        return result

    monkeypatch.setattr(ProjectRepository, "get", wrapped)
    result = NovelOrchestrator(llm=None).config_project("novel_a", title="新题")
    saved = original_get(repo, "novel_a")

    assert result["status"] == "configured"
    assert saved is not None
    assert saved.title == "新题"
    assert saved.progress["current_chapter"] == 6


def test_cycle_accounts_for_a_committed_chapter_before_writing_another(pg_pool):
    manifest = _seed_project(_manifest("novel_a", progress={"current_chapter": 0, "total_published_words": 0}))
    QueueRepository().upsert("novel_a", datetime(2026, 6, 1, tzinfo=timezone.utc))
    llm = FakeLLM(["should not generate"])
    orch = NovelOrchestrator(llm)

    # Atomic final_commit records chapter + progress + daily queue counter in one transaction.
    from ai_novel.models import BeatSheet
    queue_update = orch.build_queue_update(manifest, 1)
    orch.final_commit(
        "novel_a",
        {
            "chapter_seq": 1,
            "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
            "n7_prose": "already published",
        },
        queue_update=queue_update,
    )

    result = orch.run_single_cycle()

    assert result["status"] in {"idle", "daily_done", "reconciled", "no_active_project"}
    assert llm.calls == 0
    assert ChapterRepository().get("novel_a", 2) is None
    assert "already published" in ChapterRepository().get("novel_a", 1).content
    assert QueueRepository().get_chapters_today("novel_a") == 1


def test_daily_cap_uses_the_scheduler_timezone(pg_pool, monkeypatch):
    """17:30 in Los Angeles is already the next UTC date. The local day still counts."""
    _seed_project(_manifest("novel_a", progress={"current_chapter": 1}))
    repo = QueueRepository()
    repo.upsert("novel_a", datetime(2026, 6, 15, tzinfo=timezone.utc))
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE publishing_queue SET chapters_today = 1, today_date = %s WHERE project_id = %s",
            (date(2026, 6, 15), "novel_a"),
        )

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            moment = datetime(2026, 6, 16, 0, 30, tzinfo=timezone.utc)
            return moment if tz is None else moment.astimezone(tz)

    monkeypatch.setattr("ai_novel.orchestrator.scheduler.datetime", Frozen)
    monkeypatch.setattr("ai_novel.db.queue_repo.datetime", Frozen)
    sched = TimeSlottedScheduler()
    manifest = ProjectRepository().get("novel_a")
    assert manifest is not None
    assert sched.is_project_daily_complete(manifest) is True


_PASS = [
    '{"branch_type": "conservative"}',
    '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
    '{"consistency_score": 9}',
    '{"scenes": []}',
    "Recovered prose.",
    '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
    '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
]


def test_successful_chapter_after_suspension_can_be_committed(pg_pool):
    llm = FakeLLM(["{}"] * 4 + _PASS)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("suspended novel")
    orch.confirm_project(pid, preferred_time_window="02:00-06:00", max_chapters_per_day=2)
    ProjectRepository().update_status(pid, "suspended")

    result = orch.run_chapter_for_project(pid, 1)
    manifest = ProjectRepository().get(pid)
    if manifest is not None and manifest.status == "serializing":
        orch.final_commit(pid, result)

    saved = ProjectRepository().get(pid)
    assert saved is not None
    assert saved.status == "serializing"
    assert saved.schedule["preferred_time_window"] == "02:00-06:00"
    assert saved.schedule["max_chapters_per_day"] == 2
    assert ChapterRepository().get(pid, 1) is not None
