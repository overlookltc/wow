"""Zero-dependency AST invariant guardrails (positive + real-counterexample tests)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_invariants.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _rules_for(root: Path) -> list:
    from scripts.check_invariants import check_invariants

    return check_invariants(root)


def test_repository_has_zero_invariant_violations():
    from scripts.check_invariants import check_invariants

    violations = check_invariants(REPO_ROOT)
    assert violations == [], "\n".join(str(v) for v in violations)


def test_cli_script_exits_zero_on_clean_repo():
    proc = subprocess.run(
        [str(Path(sys.executable)), str(SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 violation" in proc.stdout.lower()


def test_single_extract_json_source_rejects_duplicate_definition(tmp_path):
    _write(tmp_path, "src/ai_novel/utils.py", "def extract_json(raw):\n    return None\n")
    _write(tmp_path, "src/ai_novel/other.py", "def _extract_json(raw):\n    return None\n")
    violations = _rules_for(tmp_path)
    assert any(v.rule == "single-extract-json-source" and "other.py" in v.path for v in violations)
    assert any("extract_json" in str(v) for v in violations)


def test_single_quality_gate_source_rejects_duplicate_definitions(tmp_path):
    _write(tmp_path, "src/ai_novel/factory/quality_gate.py", "def low_score_count(report):\n    return 0\n")
    _write(tmp_path, "src/ai_novel/factory/other.py", "def _scores_below_thresholds(r, t):\n    return []\n")
    violations = _rules_for(tmp_path)
    assert any(v.rule == "single-quality-gate-source" and "other.py" in v.path for v in violations)


def test_l2_store_forbids_broad_exception_handler_even_with_raise(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/memory/l2_store.py",
        "def read():\n    try:\n        return 1\n    except Exception as exc:\n        raise ValueError('x') from exc\n",
    )
    violations = _rules_for(tmp_path)
    assert any(v.rule == "no-broad-except-in-l2-store" for v in violations)


def test_commit_chapter_forbids_exception_handler_without_raise(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/app.py",
        "class NovelOrchestrator:\n"
        "    def _commit_chapter(self, project_id, result, *, conn):\n"
        "        try:\n"
        "            return 1\n"
        "        except Exception:\n"
        "            pass\n",
    )
    violations = _rules_for(tmp_path)
    assert any(v.rule == "no-silent-except-in-commit-chapter" for v in violations)


def test_commit_chapter_allows_exception_handler_that_reraises(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/app.py",
        "class NovelOrchestrator:\n"
        "    def _commit_chapter(self, project_id, result, *, conn):\n"
        "        try:\n"
        "            return 1\n"
        "        except Exception:\n"
        "            raise\n",
    )
    assert _rules_for(tmp_path) == []


def test_naive_datetime_now_forbidden_in_db_orchestrator_and_memory(tmp_path):
    for scope in ("db", "orchestrator", "memory"):
        _write(
            tmp_path,
            f"src/ai_novel/{scope}/naive.py",
            "from datetime import datetime\ndef bad():\n    return datetime.now()\n",
        )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-naive-datetime-now"]
    assert len(matched) == 3
    assert {Path(v.path).parts[-2] for v in matched} == {"db", "orchestrator", "memory"}

    clean = tmp_path / "clean"
    for scope in ("db", "orchestrator", "memory"):
        _write(
            clean,
            f"src/ai_novel/{scope}/aware.py",
            "from datetime import datetime, timezone\ndef good():\n    return datetime.now(timezone.utc)\n",
        )
    assert _rules_for(clean) == []


def test_sqlite3_forbidden_everywhere_in_src(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/db/connection.py",
        "import sqlite3\ndef open_db(path):\n    return sqlite3.connect(path)\n",
    )
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/scheduler.py",
        "from sqlite3 import connect as s_connect\ndef status(p):\n    return s_connect(str(p))\n",
    )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-direct-sqlite3-connect"]
    assert len(matched) == 4
    assert all("PGPool" in v.fix for v in matched)


def test_filelock_import_forbidden_everywhere_in_src(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/scheduler.py",
        "from filelock import FileLock, Timeout\n",
    )
    _write(
        tmp_path,
        "src/ai_novel/cli.py",
        "import filelock\n",
    )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-filelock-import"]
    assert len(matched) == 2
    assert {Path(v.path).name for v in matched} == {"scheduler.py", "cli.py"}
    assert all("advisory_lock" in v.fix for v in matched)


def test_direct_psycopg_connect_and_pool_rejected_outside_pg_pool(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/db/user_repo.py",
        "import psycopg as pg\n"
        "from psycopg import connect as pg_connect, Connection as Conn, AsyncConnection\n"
        "import psycopg_pool as pp\n"
        "from psycopg_pool import ConnectionPool as CP, AsyncConnectionPool as ACP\n"
        "def bad(dsn):\n"
        "    pg.connect(dsn)\n"
        "    pg.Connection.connect(dsn)\n"
        "    pg.AsyncConnection.connect(dsn)\n"
        "    Conn.connect(dsn)\n"
        "    AsyncConnection.connect(dsn)\n"
        "    pg_connect(dsn)\n"
        "    pp.ConnectionPool(dsn)\n"
        "    pp.AsyncConnectionPool(dsn)\n"
        "    CP(dsn)\n"
        "    ACP(dsn)\n",
    )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-direct-psycopg-connect"]
    assert len(matched) == 10
    assert all("user_repo.py" in v.path for v in matched)
    assert all("PGPool" in v.fix for v in matched)

    clean = tmp_path / "clean"
    _write(
        clean,
        "src/ai_novel/db/pg_pool.py",
        "import psycopg\n"
        "from psycopg_pool import ConnectionPool, AsyncConnectionPool\n"
        "def make_pool(dsn):\n"
        "    return ConnectionPool(dsn)\n"
        "def raw(dsn):\n"
        "    return psycopg.Connection.connect(dsn)\n",
    )
    _write(
        clean,
        "src/ai_novel/db/user_repo.py",
        "from ai_novel.db.pg_pool import PGPool\n"
        "def load():\n"
        "    with PGPool.connection() as conn:\n"
        "        return conn\n",
    )
    assert _rules_for(clean) == []


def test_direct_manifest_validate_json_rejected_everywhere_in_src(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/utils.py",
        "from ai_novel.models import ProjectManifest\n"
        "def load(text):\n"
        "    return ProjectManifest.model_validate_json(text)\n",
    )
    _write(
        tmp_path,
        "src/ai_novel/api/routes/novels.py",
        "from ai_novel.models import ProjectManifest as PM\n"
        "def profile(manifest_path):\n"
        "    return PM.model_validate_json(manifest_path.read_text(encoding='utf-8'))\n",
    )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-direct-manifest-validate-json"]
    assert len(matched) == 2
    assert all("ProjectRepository" in v.fix for v in matched)


def test_direct_l2_documents_sql_rejected_outside_memory_package(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/app.py",
        "def read_raw(conn, pid):\n"
        "    return conn.execute('SELECT payload FROM l2_documents WHERE project_id = %s', (pid,))\n"
        "def write_raw(conn, pid):\n"
        "    col = 'payload'\n"
        "    return conn.execute(f'UPDATE l2_documents SET {col} = %s WHERE project_id = %s', ('{}', pid))\n",
    )
    violations = _rules_for(tmp_path)
    matched = [v for v in violations if v.rule == "no-direct-l2-documents-bypass"]
    assert len(matched) == 2
    assert all("app.py" in v.path for v in matched)
    assert all("L2Store" in v.fix for v in matched)

    clean = tmp_path / "clean"
    _write(
        clean,
        "src/ai_novel/memory/l2_store.py",
        "def read_raw(conn, pid):\n"
        "    return conn.execute('SELECT payload FROM l2_documents WHERE project_id = %s', (pid,))\n",
    )
    _write(
        clean,
        "src/ai_novel/orchestrator/app.py",
        '"""Docs may mention SELECT * FROM l2_documents without bypassing L2Store."""\n'
        "from ai_novel.memory.l2_store import L2Store\n"
        "def poll(project_id):\n"
        "    return L2Store(project_id).read_payload('Psycho_Matrix')\n",
    )
    assert _rules_for(clean) == []


def test_script_cli_reports_violation_and_exits_nonzero(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/orchestrator/naive.py",
        "from datetime import datetime\ndef bad():\n    return datetime.now()\n",
    )
    proc = subprocess.run(
        [str(Path(sys.executable)), str(SCRIPT), str(tmp_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    combined = proc.stdout + proc.stderr
    assert "no-naive-datetime-now" in combined
    assert "datetime.now()" in combined
