"""Zero-dependency AST invariant guardrails (positive + real-counterexample tests)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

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
    assert "violation" not in proc.stdout.lower() or "0 violation" in proc.stdout.lower()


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
        "    def _commit_chapter(self, project_id, result):\n"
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
        "    def _commit_chapter(self, project_id, result):\n"
        "        try:\n"
        "            return 1\n"
        "        except Exception:\n"
        "            raise\n",
    )
    assert _rules_for(tmp_path) == []


def test_db_forbids_naive_datetime_now_but_allows_timezone_aware(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/db/naive.py",
        "from datetime import datetime\ndef bad():\n    return datetime.now()\n",
    )
    violations = _rules_for(tmp_path)
    assert any(v.rule == "no-naive-datetime-now-in-db" and "naive.py" in v.path for v in violations)

    clean = tmp_path / "clean"
    _write(
        clean,
        "src/ai_novel/db/aware.py",
        "from datetime import datetime, timezone\ndef good():\n    return datetime.now(timezone.utc)\n",
    )
    assert _rules_for(clean) == []


def test_script_cli_reports_violation_and_exits_nonzero(tmp_path):
    _write(
        tmp_path,
        "src/ai_novel/db/naive.py",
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
    assert "no-naive-datetime-now-in-db" in combined
    assert "datetime.now()" in combined
