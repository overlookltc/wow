"""Regression tests for the P3 defects found in the final PG migration review."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.pg_pool import PGPool, validate_pool_bounds
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.user.models import User
from ai_novel.user.service import UserService
from ai_novel.user.store import UserStore
from tests._pg_helpers import create_chapter
from tests.test_pg_final_review_p2_fixes import _AgentLLM, _run_cli
from tests.test_pg_stage5_orchestrator import _seed_serializing_project

_SETUP_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_local_prod_env.sh"


# ── 1. One busy project must not hold up the others ───────────────────

@pytest.fixture
def busy_project(pg_pool, pg_test_url):
    """A due project whose advisory lock is held by another worker."""
    pid = _seed_serializing_project(pg_pool, "a_busy")
    with psycopg.connect(pg_test_url, autocommit=True) as worker:
        worker.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (f"project:{pid}",))
        yield pid


def _queue_status(project_id: str) -> str:
    return next(q["status"] for q in QueueRepository().list_all() if q["project_id"] == project_id)


def test_cycle_moves_on_to_the_next_project_when_one_is_locked(pg_pool, busy_project):
    free = _seed_serializing_project(pg_pool, "b_free")

    result = NovelOrchestrator(_AgentLLM()).run_single_cycle()

    assert (result["status"], result["project_id"]) == ("generated", free)
    assert ChapterRepository().get(free, 1) is not None
    assert _queue_status(busy_project) == "pending"


def test_cycle_recovers_a_stale_project_while_another_is_locked(pg_pool, busy_project, monkeypatch):
    stale = _seed_serializing_project(pg_pool, "b_stale")
    with PGPool.transaction() as conn:
        conn.execute("UPDATE publishing_queue SET status = 'running' WHERE project_id = %s", (stale,))
    monkeypatch.setattr(TimeSlottedScheduler, "_list_stale_running_candidates", lambda *a: [stale])
    monkeypatch.setattr(TimeSlottedScheduler, "_reclaim_stale_running", lambda *a: True)

    result = NovelOrchestrator(_AgentLLM()).run_single_cycle()

    assert (result["status"], result["project_id"]) == ("generated", stale)


def test_cycle_still_reports_locked_when_nothing_else_is_due(busy_project):
    llm = _AgentLLM()
    result = NovelOrchestrator(llm).run_single_cycle()
    assert (result["status"], result["project_id"]) == ("locked", busy_project)
    assert llm.calls == 0
    assert _queue_status(busy_project) == "pending"


# ── 2. Reader accounts ────────────────────────────────────────────────

def test_cli_user_create_refuses_an_existing_id(pg_pool, pg_test_url, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    UserStore().save_user(User(user_id="bob", nickname="Bob", avatar="http://a/x.png", settings={"theme": "dark"}))
    before = UserStore().get_user("bob")

    assert _run_cli(monkeypatch, "user", "create", "--user-id", "bob") == 1

    assert "already exists" in capsys.readouterr().err
    assert UserStore().get_user("bob") == before


@pytest.mark.parametrize("existing", [False, True], ids=["new_user", "blank_token"])
def test_concurrent_get_or_create_returns_the_stored_token(pg_pool, monkeypatch, existing):
    if existing:
        UserStore().save_user(User(user_id="reader", nickname="Bob"))
        with PGPool.transaction() as conn:
            conn.execute("UPDATE users SET api_token = '' WHERE user_id = 'reader'")
    barrier = threading.Barrier(2)
    original = UserStore.get_user

    def read_together(self, user_id, conn=None):
        user = original(self, user_id, conn=conn)
        if user is None or not user.api_token:
            barrier.wait(timeout=5)  # both callers saw the account without a token
        return user

    monkeypatch.setattr(UserStore, "get_user", read_together)
    with ThreadPoolExecutor(2) as executor:
        users = list(executor.map(lambda _: UserService().get_or_create_user("reader"), range(2)))

    stored = original(UserStore(), "reader")
    assert stored.api_token
    assert {u.api_token for u in users} == {stored.api_token}
    assert stored.nickname == ("Bob" if existing else "A Quiet Reader")


# ── 3. setup_local_prod_env.sh ────────────────────────────────────────

def _run_setup(root: Path) -> str:
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    script = shutil.copy(_SETUP_SCRIPT, root / "scripts")
    return subprocess.run(["bash", script], cwd=root, check=True, capture_output=True, text=True).stdout


def _sourced(root: Path, name: str) -> str:
    """Load the file the way the script tells the operator to."""
    env = {k: v for k, v in os.environ.items() if k != name}
    command = f'set -a && source .env.prod.local && set +a && printf %s "${name}"'
    return subprocess.run(["bash", "-c", command], cwd=root, env=env, check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("quote", ["", '"', "'"], ids=["bare", "double_quoted", "single_quoted"])
def test_setup_script_keeps_database_url_with_shell_characters(tmp_path, quote):
    url = "postgresql://u:p$1'x@db/novel?sslmode=require&connect_timeout=5"
    if quote == "'":
        url = url.replace("'", "")
    (tmp_path / ".env").write_text(f"DEEPSEEK_API_KEY=sk-test\nDATABASE_URL={quote}{url}{quote}\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert _sourced(tmp_path, "DATABASE_URL") == url


@pytest.mark.parametrize("line", ["", "DATABASE_URL=\n"], ids=["missing", "empty"])
def test_setup_script_adds_database_url_to_an_existing_env_file(tmp_path, line):
    env_file = tmp_path / ".env.prod.local"
    original = f"{line}CUSTOM=1\nDEEPSEEK_API_KEY=sk-existing"  # no trailing newline
    env_file.write_text(original, encoding="utf-8")
    (tmp_path / ".env").write_text("DATABASE_URL=postgresql://u:p@db/novel\n", encoding="utf-8")

    _run_setup(tmp_path)

    assert env_file.read_text(encoding="utf-8").startswith(original + "\n")
    assert _sourced(tmp_path, "DATABASE_URL") == "postgresql://u:p@db/novel"
    assert _sourced(tmp_path, "DEEPSEEK_API_KEY") == "sk-existing"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    after_first_run = env_file.read_text(encoding="utf-8")
    assert "SKIP" in _run_setup(tmp_path)
    assert env_file.read_text(encoding="utf-8") == after_first_run


# ── 4. Pool size ──────────────────────────────────────────────────────

def test_pool_requires_a_second_connection_next_to_the_advisory_lock():
    with pytest.raises(ValueError, match="DB_POOL_MAX_SIZE"):
        validate_pool_bounds(1, 1)
    assert validate_pool_bounds(1, 2) == (1, 2)


def test_smallest_allowed_pool_can_generate_a_chapter(pg_test_url, pg_pool):
    PGPool.close()
    PGPool.configure(pg_test_url, min_size=1, max_size=2, timeout=5)
    try:
        _seed_serializing_project(pg_pool)
        assert NovelOrchestrator(_AgentLLM()).run_single_cycle()["status"] == "generated"
    finally:
        PGPool.close()


# ── 5. CLI errors ─────────────────────────────────────────────────────

def test_cli_reports_file_errors_without_a_traceback(pg_pool, pg_test_url, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    create_chapter("book", 1)
    with PGPool.transaction() as conn:
        conn.execute("""UPDATE projects SET progress = '{"current_chapter": 1}' WHERE project_id = 'book'""")
    target = tmp_path / "taken"
    target.write_text("x", encoding="utf-8")

    assert _run_cli(monkeypatch, "export", "book", "--out", str(target)) == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_cli_reports_an_unreachable_database_without_a_traceback(pg_pool, monkeypatch, capsys):
    PGPool.close()
    PGPool.configure("postgresql://u:p@127.0.0.1:1/ai_novel_test", min_size=1, max_size=2, timeout=0.5)
    try:
        assert _run_cli(monkeypatch, "status") == 1
        assert "Error: database error: " in capsys.readouterr().err
    finally:
        PGPool.close()
