"""Stage P5 acceptance tests: PG advisory lock, staged init, atomic final_commit, scheduler."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store, _DEFAULT_MODULE_SPECS
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import BeatSheet, ChapterSummary, KeyEvent, ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator, ProjectAlreadyExists
from ai_novel.orchestrator.init_phase import InitPhaseError, InitPhaseRunner
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.user.models import User
from ai_novel.user.service import UserService


class _ScriptedLLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self._idx = 0

    def invoke(self, _prompt: str) -> str:
        if self._idx >= len(self._responses):
            return "{}"
        value = self._responses[self._idx]
        self._idx += 1
        return value

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def _valid_init_responses() -> list[str]:
    return [
        json.dumps(
            {
                "genre": "悬疑",
                "sub_genre": "刑侦",
                "tone": "冷峻",
                "pov": "third",
                "title_candidates": ["雾城档案", "灰塔谜踪", "无声证词"],
                "logline": "一名档案员从旧案中拼出真相。",
                "tropes": ["悬疑", "反转", "群像"],
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "setting": "雨夜不断的港口城市",
                "eras": ["新历"],
                "factions": ["港务局", "档案署"],
                "active_locations": [{"loc_id": "LOC_1", "name": "地下档案库"}],
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "themes": ["记忆与代价"],
                "volume_structure": [{"volume": 1, "chapters": 10, "summary": "初入旧案"}],
                "seeds": ["消失的第三份笔录"],
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "protagonist": {"name": "林渊", "role": "档案员"},
                "supporting": [{"name": "苏黎", "role": "法医"}],
                "relationship_web": "林渊与苏黎互为搭档",
            },
            ensure_ascii=False,
        ),
    ]


def _make_sample_result(chapter_seq: int = 1, *, has_plot_choice: bool = False) -> dict[str, Any]:
    chapter_id = f"CH_{chapter_seq:03d}"
    beat = BeatSheet(
        chapter_id=chapter_id,
        chapter_title=f"第{chapter_seq}章标题",
        structural_role="SETUP",
        has_plot_choice=has_plot_choice,
        plot_choice={
            "question": "林渊下一步去哪？",
            "option_a": "档案馆",
            "impact_a": "→ 发现线索",
            "option_b": "旧码头",
            "impact_b": "→ 遭遇伏击",
        }
        if has_plot_choice
        else {},
    )
    summary = ChapterSummary(
        chapter_id=chapter_id,
        title=f"第{chapter_seq}章标题",
        summary_200="林渊在雨夜调查旧案档案。",
        key_events=[
            KeyEvent(
                event_type="discovery",
                characters_involved=["林渊"],
                location="地下档案库",
                outcome="发现了第三份笔录",
            )
        ],
    )
    return {
        "chapter_seq": chapter_seq,
        "n4_narrative_decision": {"seeds_to_plant": [f"新线索_{chapter_seq}"]},
        "n5_beat_sheet": beat,
        "n3_character_audit": {
            "consistency_score": 9,
            "veto_power_exercised": False,
            "character_states": {"林渊": {"mood": "警觉"}},
        },
        "n7_prose": f"# 第{chapter_seq}章标题\n\n" + ("雨夜的档案库灯火通明，林渊翻开泛黄的卷宗。" * 6),
        "chapter_summary": summary,
        "n8_beta_report": {"verdict": "Pass", "scores": {"pacing": 8}},
        "n9_critic_report": {"overall_verdict": "Pass", "scores": {"theme": 8}},
        "n10_cover_output": {"visual_style_dna": {"art_style": "noir"}},
    }


def _seed_serializing_project(pg_pool, project_id: str = "demo_book", current_chapter: int = 0) -> str:
    orch = NovelOrchestrator(_ScriptedLLM(_valid_init_responses()))
    runner = InitPhaseRunner(project_id, orch.llm)
    runner.run("悬疑测试")
    manifest = ProjectManifest(
        project_id=project_id,
        status="init",
        title="雾城档案",
        genre="悬疑",
        created_at=datetime.now(timezone.utc),
        progress={"current_chapter": current_chapter, "total_published_words": current_chapter * 100},
    )
    runner.persist(manifest)
    SchedulerConfig().save(
        {
            "timezone": "UTC",
            "cooldown_minutes": 0.0,
            "lock_timeout_minutes": 5.0,
            "default_window_hours": 4.0,
        }
    )
    res = orch.confirm_project(project_id, preferred_time_window=None, max_chapters_per_day=3)
    assert res["status"] == "confirmed"
    return project_id


# ── init_project & InitPhaseRunner ────────────────────────────────────

def test_init_project_persists_project_13_l2_l1_and_returns_proposal(pg_pool, tmp_path):
    orch = NovelOrchestrator(_ScriptedLLM(_valid_init_responses()))
    pid, proposal = orch.init_project_with_proposal("fog_city_case")

    assert pid == "fog_city_case"
    assert "# Story Proposal" in proposal
    assert "雾城档案" in proposal
    assert not list(tmp_path.rglob("project_proposal.md"))

    proj = ProjectRepository().get(pid)
    assert proj is not None
    assert proj.status == "init"
    assert proj.title == "雾城档案"

    modules = set(L2Store(pid).list_modules())
    expected = {name for _, name in _DEFAULT_MODULE_SPECS}
    assert len(modules) == 13
    assert modules == expected

    with pg_pool.connection() as conn:
        l1_row = conn.execute(
            "SELECT project_id FROM l1_buffers WHERE project_id = %s", (pid,)
        ).fetchone()
    assert l1_row is not None

    # Duplicate initialization raises ProjectAlreadyExists without corrupting existing data.
    with pytest.raises(ProjectAlreadyExists):
        NovelOrchestrator(_ScriptedLLM(_valid_init_responses())).init_project("fog_city_case")


def test_init_project_llm_failure_touches_zero_db_rows(pg_pool):
    orch = NovelOrchestrator(_ScriptedLLM(["not-json", "still-bad", "bad", "bad"]))
    with pytest.raises(InitPhaseError):
        orch.init_project("broken_init_book")

    assert ProjectRepository().list_all() == []
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS cnt FROM l2_documents").fetchone()["cnt"] == 0
        assert conn.execute("SELECT COUNT(*) AS cnt FROM l1_buffers").fetchone()["cnt"] == 0


def test_init_phase_persist_failure_rolls_back_all_tables(pg_pool, monkeypatch):
    runner = InitPhaseRunner("rollback_init_book", _ScriptedLLM(_valid_init_responses()))
    runner.run("回滚测试")
    manifest = ProjectManifest(
        project_id="rollback_init_book",
        status="init",
        title="回滚测试",
        genre="悬疑",
        created_at=datetime.now(timezone.utc),
    )

    real_write = L2Store.write
    calls = {"n": 0}

    def _boom_on_fifth(self, doc, conn=None):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("injected L2 write failure")
        return real_write(self, doc, conn=conn)

    monkeypatch.setattr(L2Store, "write", _boom_on_fifth)
    with pytest.raises(RuntimeError, match="injected L2 write failure"):
        runner.persist(manifest)

    assert ProjectRepository().get("rollback_init_book") is None
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS cnt FROM l2_documents").fetchone()["cnt"] == 0
        assert conn.execute("SELECT COUNT(*) AS cnt FROM l1_buffers").fetchone()["cnt"] == 0


# ── final_commit single-transaction ACID ──────────────────────────────

def test_final_commit_success_writes_all_tables_atomically(pg_pool):
    pid = _seed_serializing_project(pg_pool, "commit_ok")
    orch = NovelOrchestrator(None)
    next_at = datetime.now(timezone.utc) + timedelta(hours=24)
    result = _make_sample_result(1, has_plot_choice=True)

    orch.final_commit(
        pid,
        result,
        queue_update={"chapter_seq": 1, "next_scheduled_at": next_at, "day": next_at.date()},
    )

    proj = ProjectRepository().get(pid)
    assert proj is not None
    assert proj.progress["current_chapter"] == 1
    assert proj.progress["total_published_words"] == len(result["n7_prose"].split())

    chapter = ChapterRepository().get(pid, 1)
    assert chapter is not None
    assert chapter.title == "第1章标题"

    assert len(L1Buffer(pid).get_recent_beat_sheets(limit=5)) == 1
    assert len(L1Buffer(pid).get_chapter_summaries()) == 1
    assert L3Builder(pid).count() > 0

    q = QueueRepository().get(pid)
    assert q is not None
    assert q["status"] == "pending"
    assert q["last_chapter_seq"] == 1

    # Post-commit best-effort interaction created
    choices = InteractService().list_plot_choices(pid)
    assert len(choices) == 1


def test_final_commit_late_failure_rolls_back_every_table(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "commit_rollback")
    orch = NovelOrchestrator(None)
    next_at = datetime.now(timezone.utc) + timedelta(hours=24)
    result = _make_sample_result(1, has_plot_choice=True)
    before_l2 = {k: v.payload for k, v in L2Store(pid).read_all().items()}

    def _boom_queue(self, project_id, chapter_seq, next_scheduled_at, day=None, conn=None):
        raise RuntimeError("injected queue failure at commit tail")

    monkeypatch.setattr(QueueRepository, "record_run", _boom_queue)

    with pytest.raises(RuntimeError, match="injected queue failure at commit tail"):
        orch.final_commit(
            pid,
            result,
            queue_update={"chapter_seq": 1, "next_scheduled_at": next_at, "day": next_at.date()},
        )

    assert ChapterRepository().list_chapters(pid, published_only=False) == []
    proj = ProjectRepository().get(pid)
    assert proj is not None
    assert proj.progress["current_chapter"] == 0
    assert proj.progress["total_published_words"] == 0

    assert L1Buffer(pid).get_recent_beat_sheets(limit=5) == []
    assert L1Buffer(pid).get_chapter_summaries() == []
    assert L3Builder(pid).count() == 0

    after_l2 = {k: v.payload for k, v in L2Store(pid).read_all().items()}
    assert after_l2 == before_l2

    q = QueueRepository().get(pid)
    assert q is not None
    assert q["last_chapter_seq"] is None
    assert q["chapters_today"] == 0


def test_final_commit_interaction_failure_preserves_committed_chapter(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "commit_interact_fail")
    orch = NovelOrchestrator(None)

    def _boom_interact(*args, **kwargs):
        raise RuntimeError("interaction service unavailable")

    monkeypatch.setattr(orch, "_auto_create_interactions", _boom_interact)
    orch.final_commit(pid, _make_sample_result(1, has_plot_choice=True))

    assert ChapterRepository().get(pid, 1) is not None
    proj = ProjectRepository().get(pid)
    assert proj is not None
    assert proj.progress["current_chapter"] == 1


# ── PGPool.advisory_lock ──────────────────────────────────────────────

def test_pg_advisory_lock_mutual_exclusion_and_release_no_leak(pg_pool):
    key = "project:lock_test"
    entered = threading.Event()
    release = threading.Event()
    results: dict[str, bool] = {}

    def _holder():
        with pg_pool.advisory_lock(key) as acquired:
            results["holder"] = acquired
            entered.set()
            release.wait(timeout=5)

    t = threading.Thread(target=_holder)
    t.start()
    assert entered.wait(timeout=5)
    assert results["holder"] is True

    # Contender must immediately observe acquired=False on a separate connection.
    with pg_pool.advisory_lock(key) as acquired_contender:
        results["contender"] = acquired_contender
    assert results["contender"] is False

    release.set()
    t.join(timeout=5)

    # Lock must be released and never leaked onto pooled connections.
    with pg_pool.advisory_lock(key) as reacquired:
        assert reacquired is True


# ── Scheduler concurrency, suspended skip, and stale running recovery ─

def test_scheduler_double_worker_does_not_double_generate(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "concurrent_book")
    QueueRepository().upsert(pid, datetime.now(timezone.utc) - timedelta(minutes=1))

    gen_lock = threading.Lock()
    gen_count = 0

    def _fake_run_chapter(self, project_id, chapter_seq):
        nonlocal gen_count
        with gen_lock:
            gen_count += 1
        time.sleep(0.15)
        return _make_sample_result(chapter_seq)

    monkeypatch.setattr(NovelOrchestrator, "run_chapter_for_project", _fake_run_chapter)

    def _worker(_):
        return NovelOrchestrator(None).run_single_cycle()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_worker, range(2)))

    assert gen_count == 1
    statuses = sorted(o["status"] for o in outcomes)
    assert statuses == ["generated", "idle"]
    assert len(ChapterRepository().list_chapters(pid, published_only=False)) == 1


def test_scheduler_never_claims_suspended_project(pg_pool):
    pid = _seed_serializing_project(pg_pool, "suspended_book")
    ProjectRepository().update_status(pid, "suspended")
    QueueRepository().upsert(pid, datetime.now(timezone.utc) - timedelta(hours=1))

    outcome = NovelOrchestrator(None).run_single_cycle()
    assert outcome["status"] == "idle"
    assert ChapterRepository().list_chapters(pid, published_only=False) == []


def test_scheduler_reclaims_stale_running_job_without_active_lock(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "stale_book")
    stale_time = datetime.now(timezone.utc) - timedelta(minutes=10)
    with pg_pool.transaction() as conn:
        # Delete and re-insert so the BEFORE UPDATE trigger does not rewrite updated_at to now().
        conn.execute("DELETE FROM publishing_queue WHERE project_id = %s", (pid,))
        conn.execute(
            """
            INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
            VALUES (%s, %s, 'running', %s)
            """,
            (pid, stale_time, stale_time),
        )

    monkeypatch.setattr(
        NovelOrchestrator,
        "run_chapter_for_project",
        lambda self, project_id, chapter_seq: _make_sample_result(chapter_seq),
    )

    outcome = TimeSlottedScheduler().run_cycle(None)
    assert outcome["status"] == "generated"
    assert outcome["project_id"] == pid
    assert outcome["chapter_seq"] == 1
    q = QueueRepository().get(pid)
    assert q is not None and q["status"] == "pending"


# ── Weighted plot choice resolution ───────────────────────────────────

def test_resolve_plot_choice_weighted_boundaries(pg_pool):
    pid = _seed_serializing_project(pg_pool, "vote_book", current_chapter=12)
    interact = InteractService()
    users = UserService()
    orch = NovelOrchestrator(None)

    choice = interact.create_plot_choice(
        project_id=pid,
        chapter_seq=1,
        chapter_title="第1章",
        question="怎么选？",
        description="",
        options=[
            PlotOption(option_id="opt_a", label="A", title="选A", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="选B", description="", hint=""),
        ],
    )

    # 1. Readers below 3 chapters are ignored even in large numbers.
    for i in range(15):
        uid = f"u_low_{i}"
        users.store.save_user(User(user_id=uid))
        users.update_progress(uid, pid, 2, "", 0)
        interact.vote_plot_choice(uid, choice.choice_id, "opt_b")
    assert orch._resolve_plot_choice(choice) == (False, None)

    # 2. Nine readers at ch >= 10 (weight capped at 1.0) => total = 9 < 10.
    for i in range(9):
        uid = f"u_hi_a_{i}"
        users.store.save_user(User(user_id=uid))
        users.update_progress(uid, pid, 12, "", 0)
        interact.vote_plot_choice(uid, choice.choice_id, "opt_a")
    assert orch._resolve_plot_choice(choice) == (False, None)

    # 3. Tie at 9.0 vs 9.0 (total = 18 >= 10, share = 50% <= 50%) => inconclusive.
    for i in range(9):
        uid = f"u_hi_b_{i}"
        users.store.save_user(User(user_id=uid))
        users.update_progress(uid, pid, 12, "", 0)
        interact.vote_plot_choice(uid, choice.choice_id, "opt_b")
    assert orch._resolve_plot_choice(choice) == (False, None)

    # 4. One more opt_b reader with ch=5 (weight=0.5) tips total=18.5 and opt_b > 50%.
    users.store.save_user(User(user_id="u_tip"))
    users.update_progress("u_tip", pid, 5, "", 0)
    interact.vote_plot_choice("u_tip", choice.choice_id, "opt_b")
    assert orch._resolve_plot_choice(choice) == (True, "opt_b")


# ── Daily maintenance per-project isolation ───────────────────────────

def test_daily_maintenance_isolates_per_project_errors(pg_pool, monkeypatch):
    bad_pid = _seed_serializing_project(pg_pool, "maint_bad")
    good_pid = _seed_serializing_project(pg_pool, "maint_good")
    orch = NovelOrchestrator(None)

    real_create = orch._create_character_poll

    def _fail_only_bad(project_id, week_label, interact):
        if project_id == bad_pid:
            raise RuntimeError("boom on bad project")
        return real_create(project_id, week_label, interact)

    monkeypatch.setattr(orch, "_create_character_poll", _fail_only_bad)
    orch._daily_maintenance()

    assert InteractService().list_character_polls(bad_pid) == []
    good_polls = InteractService().list_character_polls(good_pid)
    assert len(good_polls) == 1
    assert any(c.name == "林渊" for c in good_polls[0].candidates)


# ── Stage P5-2b review regressions ────────────────────────────────────

def test_scheduler_allows_multiple_chapters_same_day_up_to_daily_cap(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "multi_cap_book")
    # _seed_serializing_project configures max_chapters_per_day=3; tighten to 2 with frequency_hours=24.
    ProjectRepository().update_schedule(
        pid,
        {
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 2,
        },
    )
    monkeypatch.setattr(
        NovelOrchestrator,
        "run_chapter_for_project",
        lambda self, project_id, chapter_seq: _make_sample_result(chapter_seq),
    )

    first = NovelOrchestrator(None).run_single_cycle()
    second = NovelOrchestrator(None).run_single_cycle()
    third = NovelOrchestrator(None).run_single_cycle()

    assert first["status"] == "generated" and first["chapter_seq"] == 1
    assert second["status"] == "generated" and second["chapter_seq"] == 2
    assert third["status"] == "idle"
    assert len(ChapterRepository().list_chapters(pid, published_only=False)) == 2


def test_scheduler_double_worker_claims_distinct_projects_in_parallel(pg_pool, monkeypatch):
    pid_a = _seed_serializing_project(pg_pool, "parallel_book_a")
    pid_b = _seed_serializing_project(pg_pool, "parallel_book_b")
    barrier = threading.Barrier(2, timeout=5)

    def _parallel_run_chapter(self, project_id, chapter_seq):
        # Proves both workers are running concurrently on distinct rows without false idle.
        barrier.wait()
        return _make_sample_result(chapter_seq)

    monkeypatch.setattr(NovelOrchestrator, "run_chapter_for_project", _parallel_run_chapter)

    def _worker(_):
        return NovelOrchestrator(None).run_single_cycle()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_worker, range(2)))

    assert all(o["status"] == "generated" for o in outcomes), outcomes
    assert {o["project_id"] for o in outcomes} == {pid_a, pid_b}
    assert len(ChapterRepository().list_chapters(pid_a, published_only=False)) == 1
    assert len(ChapterRepository().list_chapters(pid_b, published_only=False)) == 1


def test_cli_confirm_runs_immediately_and_cli_continue_rolls_back_atomically(
    pg_pool, monkeypatch, capsys
):
    import sys

    from ai_novel import cli

    pid = "cli_tx_book"
    runner = InitPhaseRunner(pid, _ScriptedLLM(_valid_init_responses()))
    runner.run("CLI 事务测试")
    runner.persist(
        ProjectManifest(
            project_id=pid,
            status="init",
            title="CLI事务书",
            genre="悬疑",
            created_at=datetime.now(timezone.utc),
        )
    )
    SchedulerConfig().save(
        {
            "timezone": "UTC",
            "cooldown_minutes": 0.0,
            "lock_timeout_minutes": 5.0,
            "default_window_hours": 4.0,
        }
    )

    monkeypatch.setattr(sys, "argv", ["ai-novel", "confirm", pid, "--max-chapters", "2"])
    cli.main()
    assert "confirmed" in capsys.readouterr().out

    # Confirmed project must be immediately eligible without waiting 24h.
    monkeypatch.setattr(
        NovelOrchestrator,
        "run_chapter_for_project",
        lambda self, project_id, chapter_seq: _make_sample_result(chapter_seq),
    )
    first = NovelOrchestrator(None).run_single_cycle()
    assert first["status"] == "generated" and first["chapter_seq"] == 1
    assert len(ChapterRepository().list_chapters(pid, published_only=False)) == 1

    # Simulate queue accounting failure during CLI continue: chapter 2 must roll back completely.
    before_l2 = {k: v.payload for k, v in L2Store(pid).read_all().items()}
    before_q = QueueRepository().get(pid)
    before_l3 = L3Builder(pid).count()

    def _boom_record_run(self, project_id, chapter_seq, next_scheduled_at, day=None, conn=None):
        raise RuntimeError("injected CLI queue failure")

    monkeypatch.setattr(QueueRepository, "record_run", _boom_record_run)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "continue", pid])
    with pytest.raises(RuntimeError, match="injected CLI queue failure"):
        cli.main()

    assert len(ChapterRepository().list_chapters(pid, published_only=False)) == 1
    proj = ProjectRepository().get(pid)
    assert proj is not None and proj.progress["current_chapter"] == 1
    assert len(L1Buffer(pid).get_chapter_summaries()) == 1
    assert L3Builder(pid).count() == before_l3
    assert {k: v.payload for k, v in L2Store(pid).read_all().items()} == before_l2
    after_q = QueueRepository().get(pid)
    assert after_q is not None
    assert after_q["last_chapter_seq"] == before_q["last_chapter_seq"]
    assert after_q["chapters_today"] == before_q["chapters_today"]


def test_cli_status_resets_yesterday_daily_count(pg_pool, monkeypatch, capsys):
    import sys

    from ai_novel import cli
    from ai_novel.orchestrator.scheduler import wall_clock

    pid = _seed_serializing_project(pg_pool, "yesterday_book")
    cfg = SchedulerConfig.load()
    yesterday = wall_clock(datetime.now(timezone.utc), cfg.timezone).date() - timedelta(days=1)
    with pg_pool.transaction() as conn:
        conn.execute(
            """
            UPDATE publishing_queue
            SET chapters_today = 2, today_date = %s
            WHERE project_id = %s
            """,
            (yesterday, pid),
        )

    monkeypatch.setattr(sys, "argv", ["ai-novel", "status"])
    cli.main()
    out = capsys.readouterr().out
    assert pid in out
    assert "today=0/3" in out
