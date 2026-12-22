"""Regression tests for the seven P2 defects found in the final PG migration review."""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from ai_novel import cli
from ai_novel.api.server import app
from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.memory.l2_store import L2Store
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.user.service import UserService
from ai_novel.utils import extract_json
from tests._pg_helpers import create_project
from tests.test_pg_stage5_orchestrator import (
    _make_sample_result,
    _ScriptedLLM,
    _seed_serializing_project,
    _valid_init_responses,
)

_PROSE = "# Rainy Night\n\n" + "Lin Yuan opened the yellowed file in the bright archive. " * 8


class _AgentLLM:
    """Answers each graph node by agent number; ``overrides`` replaces single answers."""

    def __init__(self, overrides: dict[str, str] | None = None, hook=None):
        scores = dict.fromkeys(
            ("logic_consistency", "plot_progression", "pacing_hook", "information_density", "thematic_alignment"), 9
        )
        self.answers = {
            "Agent 4": json.dumps({"seeds_to_plant": ["线索"], "branch_type": "conservative"}),
            "Agent 5": json.dumps({"chapter_id": "CH_001", "chapter_title": "Rainy Night", "structural_role": "SETUP"}),
            "Agent 3": json.dumps({"consistency_score": 9, "veto_power_exercised": False, "vetoed_beats": []}),
            "Agent 6": json.dumps({"scenes": []}),
            "Agent 7": _PROSE,
            "Agent 8": json.dumps({"verdict": "Pass", "scores": scores}),
            "Agent 9": json.dumps({"overall_verdict": "Pass", "scores": {"theme": 9}}),
            "Agent 10": json.dumps({"visual_style_dna": {"art_style": "noir"}}),
            **(overrides or {}),
        }
        self.hook = hook
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        agent = re.search(r"Agent \d+", prompt).group(0)
        if self.hook is not None:
            self.hook(agent)
        return self.answers[agent]

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def _run_cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr("sys.argv", ["ai-novel", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


# ── 1. Characters and numbers PostgreSQL cannot store ─────────────────

def test_extract_json_cleans_text_postgres_cannot_store():
    data = extract_json(r'{"a\u0000b": ["x\u0000y", {"k": "\ud83d!"}], "emoji": "\ud83d\ude00", "n": 1.5}')
    assert data == {"ab": ["xy", {"k": "!"}], "emoji": "😀", "n": 1.5}
    # A raw NUL inside the payload must not make otherwise valid JSON unparseable.
    assert extract_json('{"a": "x\x00y"}') == {"a": "xy"}


@pytest.mark.parametrize("literal", ["1e999", "-1e999", "NaN", "Infinity"])
def test_extract_json_rejects_non_finite_numbers(literal):
    assert extract_json('{"score": %s}' % literal) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"Agent 7": _PROSE.replace("archive", "arch\x00ive")},
        {"Agent 5": r'{"chapter_id": "CH_001", "chapter_title": "Rainy\u0000 Night", "structural_role": "SETUP"}'},
        {"Agent 3": r'{"consistency_score": 9, "character_states": {"林渊": {"mood": "\u0000警觉"}}}'},
        {"Agent 10": r'{"visual_style_dna": {"art_style": "noir\u0000"}}'},
    ],
    ids=["n7_prose", "n5_title", "n3_state", "n10_cover"],
)
def test_nul_in_llm_output_does_not_lose_the_chapter(pg_pool, overrides):
    pid = _seed_serializing_project(pg_pool)
    result = NovelOrchestrator(_AgentLLM(overrides)).run_single_cycle()

    assert result["status"] == "generated", result
    chapter = ChapterRepository().get(pid, 1)
    assert chapter.title == "Rainy Night"
    assert chapter.content.count("archive") == 8
    assert "\x00" not in chapter.content


def test_nul_in_review_notes_still_trips_the_circuit_breaker(pg_pool):
    pid = _seed_serializing_project(pg_pool)
    reject = r'{"verdict": "Reject", "scores": {}, "revision_notes": "节奏\u0000太慢"}'

    assert NovelOrchestrator(_AgentLLM({"Agent 8": reject})).run_single_cycle()["status"] == "suspended"

    project = ProjectRepository().get(pid)
    assert project.status == "suspended"
    assert "节奏太慢" in project.quality_gate["failed_attempts"][0]["reasons"][0]
    # A suspended project must not burn another round of LLM calls.
    retry = _AgentLLM({"Agent 8": reject})
    assert NovelOrchestrator(retry).run_single_cycle()["status"] == "idle"
    assert retry.calls == 0


def test_init_survives_nul_in_llm_output(pg_pool):
    responses = [r.replace("雨夜不断", r"雨夜\u0000不断") for r in _valid_init_responses()]
    pid = NovelOrchestrator(_ScriptedLLM(responses)).init_project("nul_init")
    assert L2Store(pid).read_payload("World_Codex")["setting"] == "雨夜不断的港口城市"


def test_reader_api_rejects_unstorable_input_without_500(pg_pool):
    create_project("api_book", progress={"current_chapter": 3})
    user = UserService().get_or_create_user("reader")
    client = TestClient(app, raise_server_exceptions=False)
    auth = {"X-User-Token": user.api_token}
    progress = {"project_id": "api_book", "chapter_seq": 1}

    def post(url, body, headers=auth):
        return client.post(url, json=body, headers=headers).status_code

    assert post("/api/users/reader/progress", {**progress, "chapter_title": "a\x00b"}) == 422
    assert post("/api/users/reader/progress", {**progress, "chapter_title": "第一章\n雨夜"}) == 200

    for kind, field in (("choices", "option_id"), ("polls", "candidate_id")):
        body = {"user_id": "reader", field: "a"}
        assert post(f"/api/{kind}/x%00y/vote", body) == 404
        # Authentication still runs before the id is looked at.
        assert post(f"/api/{kind}/x%00y/vote", body, {"X-User-Token": "wrong"}) == 401

    url = "/api/novels/api_book/chapters"
    assert client.get(url, params={"offset": 2**63}).status_code == 422
    assert client.get(url, params={"offset": 1_000_000}).json()["data"]["chapters"] == []


# ── 2. A worker that lost its advisory lock must not undo a published chapter ──

@pytest.mark.parametrize("takeover_attempt", [1, 3], ids=["first_attempt", "last_attempt"])
def test_stale_worker_cannot_roll_back_or_suspend_a_published_chapter(pg_pool, takeover_attempt):
    pid = _seed_serializing_project(pg_pool)
    l2 = L2Store(pid)
    reviews = 0
    published = {}

    def takeover(agent: str) -> None:
        nonlocal reviews
        if agent != "Agent 8":
            return
        reviews += 1
        if reviews == takeover_attempt:
            NovelOrchestrator(None).final_commit(pid, _make_sample_result(1))
            published.update({name: l2.read_payload(name) for name in l2.list_modules()})

    reject = '{"verdict": "Reject", "scores": {}, "revision_notes": "慢"}'
    stale = NovelOrchestrator(_AgentLLM({"Agent 8": reject}, hook=takeover))
    with pytest.raises(ValueError, match="not the next chapter"):
        stale.run_chapter_for_project(pid, 1)

    project = ProjectRepository().get(pid)
    assert project.status == "serializing"
    assert project.progress["current_chapter"] == 1
    assert published["POV_Registry"]["chapter_assignments"]
    assert {name: l2.read_payload(name) for name in l2.list_modules()} == published


# ── 3. Dead pooled connections ────────────────────────────────────────

def test_pool_replaces_connections_dropped_by_the_server(pg_test_url, pg_pool):
    size = 6
    PGPool.close()
    pool = PGPool.configure(pg_test_url, min_size=size, max_size=size)
    try:
        pool.wait()
        held = [pool.getconn() for _ in range(size)]
        pids = [conn.info.backend_pid for conn in held]
        for conn in held:
            pool.putconn(conn)
        with psycopg.connect(pg_test_url, autocommit=True) as admin:
            for pid in pids:
                assert admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,)).fetchone()[0]

        # The first caller meets every dead connection; it must not wait out a backoff for each.
        started = time.monotonic()
        with PGPool.advisory_lock("project:after_restart") as acquired:
            assert acquired
        for _ in range(size):
            with PGPool.transaction() as conn:
                assert conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        assert time.monotonic() - started < 5
    finally:
        PGPool.close()


# ── 4. Deleting a project while readers vote ──────────────────────────

def _wait_for_blocked_backends(count: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with PGPool.connection() as probe:
            blocked = probe.execute(
                "SELECT count(*) AS n FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            ).fetchone()["n"]
        if blocked >= count:
            return
        time.sleep(0.01)
    pytest.fail(f"expected {count} blocked backend(s)")


@pytest.mark.parametrize("kind", ["plot_choice", "character_poll"])
def test_delete_neither_deadlocks_nor_starves_behind_votes(pg_pool, monkeypatch, kind):
    create_project("del_book")
    for user_id in ("voter", "late_voter"):
        UserService().get_or_create_user(user_id)
    service = InteractService()
    if kind == "plot_choice":
        option = PlotOption(option_id="a", label="A", title="A", description="", hint="")
        target = service.create_plot_choice("del_book", 1, "t", "q", "", [option]).choice_id
        vote = service.vote_plot_choice
    else:
        candidate = CharacterCandidate(candidate_id="a", name="甲", role="主角", quote="", avatar_gradient=["#000", "#111"])
        target = service.create_character_poll("del_book", "2026-W01", "q", [candidate]).poll_id
        vote = service.vote_character_poll

    row_locked, resume = threading.Event(), threading.Event()
    original = InteractStore.get_user_vote

    def pause_first_vote(self, user_id, poll_id, conn=None):
        if user_id == "voter":  # now holds its choice/poll row lock
            row_locked.set()
            assert resume.wait(10)
        return original(self, user_id, poll_id, conn=conn)

    monkeypatch.setattr(InteractStore, "get_user_vote", pause_first_vote)
    with ThreadPoolExecutor(3) as executor:
        try:
            voting = executor.submit(vote, "voter", target, "a")
            assert row_locked.wait(5)
            deleting = executor.submit(ProjectRepository().delete, "del_book")
            _wait_for_blocked_backends(1)
            late = executor.submit(vote, "late_voter", target, "a")
            _wait_for_blocked_backends(2)
        finally:
            resume.set()
        assert voting.result(timeout=15).total_votes == 1
        assert deleting.result(timeout=15) is True
        # Votes that arrive after the delete queue behind it instead of overtaking it forever.
        with pytest.raises(ValueError, match="not found"):
            late.result(timeout=15)
    assert ProjectRepository().get("del_book") is None


# ── 5. Deleting a project that is being generated ─────────────────────

def test_cli_delete_refuses_while_project_lock_is_held(pg_pool, pg_test_url, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    create_project("busy_book")

    with psycopg.connect(pg_test_url, autocommit=True) as worker:
        key = "project:busy_book"
        assert worker.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0]
        assert _run_cli(monkeypatch, "delete", "busy_book", "--force") == 1
        assert "locked" in capsys.readouterr().out
        assert ProjectRepository().get("busy_book") is not None

    assert _run_cli(monkeypatch, "delete", "busy_book", "--force") == 0
    assert ProjectRepository().get("busy_book") is None


# ── 6. Weekly character poll created by several workers ───────────────

def test_concurrent_maintenance_creates_one_weekly_poll(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool)
    barrier = threading.Barrier(2)
    original = InteractService.create_character_poll

    def create_together(self, *args, **kwargs):
        barrier.wait(timeout=5)  # both workers already saw "no poll this week"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(InteractService, "create_character_poll", create_together)
    with ThreadPoolExecutor(2) as executor:
        list(executor.map(lambda _: NovelOrchestrator(None)._daily_maintenance(), range(2)))

    polls = InteractService().list_character_polls(pid)
    assert [p.status for p in polls] == ["active"]


def test_manual_poll_create_still_replaces_this_weeks_poll(pg_pool, pg_test_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    pid = _seed_serializing_project(pg_pool)
    NovelOrchestrator(None)._daily_maintenance()

    assert _run_cli(monkeypatch, "interact", "poll", "create", pid) == 0

    polls = InteractService().list_character_polls(pid)
    assert sorted(p.status for p in polls) == ["active", "closed"]
    assert len({p.week_label for p in polls}) == 1


# ── 7. Overlapping windows confirmed or configured at the same time ───

@pytest.mark.parametrize(
    ("command", "done"), [("confirm_project", "confirmed"), ("config_project", "configured")]
)
def test_concurrent_schedule_changes_cannot_take_overlapping_windows(pg_pool, monkeypatch, command, done):
    pids = ("win_a", "win_b")
    for pid in pids:
        create_project(pid)
    barrier = threading.Barrier(2)
    original = TimeSlottedScheduler.detect_conflicts

    def detect_together(self, *args, **kwargs):
        conflicts = original(self, *args, **kwargs)
        try:
            barrier.wait(timeout=1)  # without serialization both have checked before either writes
        except threading.BrokenBarrierError:
            pass
        return conflicts

    monkeypatch.setattr(TimeSlottedScheduler, "detect_conflicts", detect_together)
    with ThreadPoolExecutor(2) as executor:
        results = list(
            executor.map(
                lambda pid: getattr(NovelOrchestrator(None), command)(pid, preferred_time_window="10:00-14:00"),
                pids,
            )
        )

    assert sorted(r["status"] for r in results) == [done, "conflict"]
    windows = [ProjectRepository().get(pid).schedule.get("preferred_time_window") for pid in pids]
    assert sorted(windows, key=str) == ["10:00-14:00", None]
