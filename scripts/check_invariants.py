#!/usr/bin/env python3
"""Zero-dependency AST guardrails for recurring defect classes.

Run directly with the project interpreter:
    .venv/bin/python scripts/check_invariants.py

Each rule encodes a mistake that previously shipped and was later fixed, so
the next change fails loudly with a pointer to the single supported source.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = frozenset({".venv", ".git", "__pycache__", ".pytest_cache", ".audit"})

EXTRACT_JSON_NAMES = {"extract_json", "_extract_json"}
QUALITY_GATE_NAMES = {
    "_scores_below_thresholds",
    "scores_below_thresholds",
    "_low_score_count",
    "low_score_count",
}
_NAIVE_DATETIME_SCOPES = ("db", "orchestrator", "memory")
_L2_DOCUMENTS_SQL_RE = re.compile(
    r"\b(?:select|insert|update|delete|truncate|alter|drop|from|into|join)\b[\s\S]*\bl2_documents\b"
    r"|\bl2_documents\b[\s\S]*\b(?:set|values|where)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str
    fix: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.path}:{self.line}: {self.message} -> fix: {self.fix}"


def _parse(path: Path) -> ast.AST | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _is_exception_type(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Name) and node.id == "Exception":
        return True
    if isinstance(node, ast.Tuple):
        return any(_is_exception_type(elt) for elt in node.elts)
    return False


def _is_broad_except(handler: ast.ExceptHandler) -> bool:
    return handler.type is None or _is_exception_type(handler.type)


def _has_raise(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Raise) for child in ast.walk(node))


def _iter_py_files(root: Path) -> list[Path]:
    """Walk ``root`` for ``*.py`` files while pruning excluded directories in place."""
    if not root.exists():
        return []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in EXCLUDED_PARTS)
        base = Path(dirpath)
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                files.append(base / filename)
    files.sort()
    return files


def _check_single_definition(
    root: Path,
    *,
    allowed_path: Path,
    names: set[str],
    rule: str,
    message: str,
    fix: str,
) -> list[Violation]:
    violations: list[Violation] = []
    allowed_rel = allowed_path.resolve()
    for path in _iter_py_files(root):
        if path.resolve() == allowed_rel:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                violations.append(
                    Violation(
                        rule=rule,
                        path=_rel(root, path),
                        line=node.lineno,
                        message=f"{message}: found def {node.name}",
                        fix=fix,
                    )
                )
    return violations


def _check_l2_store(root: Path) -> list[Violation]:
    path = root / "src" / "ai_novel" / "memory" / "l2_store.py"
    tree = _parse(path)
    if tree is None:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and _is_broad_except(node):
            violations.append(
                Violation(
                    rule="no-broad-except-in-l2-store",
                    path=_rel(root, path),
                    line=node.lineno,
                    message="l2_store.py must not contain a broad except Exception handler",
                    fix="catch the specific validation/parse exception and preserve the error context",
                )
            )
    return violations


def _iter_commit_chapter_functions(tree: ast.AST):
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "NovelOrchestrator":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "_commit_chapter":
                    found.append(item)
    if not found:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_commit_chapter":
                found.append(node)
    return found


def _check_commit_chapter(root: Path) -> list[Violation]:
    path = root / "src" / "ai_novel" / "orchestrator" / "app.py"
    tree = _parse(path)
    if tree is None:
        return []
    violations: list[Violation] = []
    for func in _iter_commit_chapter_functions(tree):
        for node in ast.walk(func):
            if isinstance(node, ast.ExceptHandler) and _is_broad_except(node) and not _has_raise(node):
                violations.append(
                    Violation(
                        rule="no-silent-except-in-commit-chapter",
                        path=_rel(root, path),
                        line=node.lineno,
                        message="NovelOrchestrator._commit_chapter swallows an except Exception without raise",
                        fix="log and re-raise (or catch a specific recoverable exception) so commit can roll back",
                    )
                )
    return violations


def _check_naive_datetime_now(root: Path, source_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for scope in _NAIVE_DATETIME_SCOPES:
        scope_root = source_root / scope
        if not scope_root.exists():
            continue
        for path in sorted(scope_root.rglob("*.py")):
            tree = _parse(path)
            if tree is None:
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "now"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "datetime"
                    and not node.args
                    and not node.keywords
                ):
                    violations.append(
                        Violation(
                            rule="no-naive-datetime-now",
                            path=_rel(root, path),
                            line=node.lineno,
                            message=f"{scope} layer calls timezone-naive datetime.now()",
                            fix="use datetime.now(timezone.utc) (or an explicit timezone)",
                        )
                    )
    return violations


def _iter_source_files(source_root: Path) -> list[Path]:
    return _iter_py_files(source_root)


def _check_no_sqlite3(repo: Path, source_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for path in _iter_source_files(source_root):
        tree = _parse(path)
        if tree is None:
            continue
        module_names = {"sqlite3"}
        connect_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sqlite3" or alias.name.startswith("sqlite3."):
                        module_names.add(alias.asname or alias.name)
                        violations.append(
                            Violation(
                                rule="no-direct-sqlite3-connect",
                                path=_rel(repo, path),
                                line=node.lineno,
                                message="sqlite3 import is forbidden across src/ai_novel/",
                                fix="use PGPool from ai_novel.db.pg_pool; SQLite has been retired",
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "sqlite3" or (node.module or "").startswith("sqlite3.")
            ):
                for alias in node.names:
                    if alias.name == "connect":
                        connect_names.add(alias.asname or alias.name)
                violations.append(
                    Violation(
                        rule="no-direct-sqlite3-connect",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message="sqlite3 import is forbidden across src/ai_novel/",
                        fix="use PGPool from ai_novel.db.pg_pool; SQLite has been retired",
                    )
                )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_direct = (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and isinstance(func.value, ast.Name)
                and func.value.id in module_names
            ) or (isinstance(func, ast.Name) and func.id in connect_names)
            if is_direct:
                violations.append(
                    Violation(
                        rule="no-direct-sqlite3-connect",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message="sqlite3.connect() is forbidden across src/ai_novel/",
                        fix="use PGPool from ai_novel.db.pg_pool; SQLite has been retired",
                    )
                )
    return violations


def _check_no_filelock_import(repo: Path, source_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for path in _iter_source_files(source_root):
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "filelock" or alias.name.startswith("filelock."):
                        violations.append(
                            Violation(
                                rule="no-filelock-import",
                                path=_rel(repo, path),
                                line=node.lineno,
                                message="filelock import is forbidden across src/ai_novel/",
                                fix=(
                                    "use PGPool.advisory_lock() or FOR UPDATE SKIP LOCKED; "
                                    "local FileLock has been retired"
                                ),
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "filelock" or (node.module or "").startswith("filelock.")
            ):
                violations.append(
                    Violation(
                        rule="no-filelock-import",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message="filelock import is forbidden across src/ai_novel/",
                        fix=(
                            "use PGPool.advisory_lock() or FOR UPDATE SKIP LOCKED; "
                            "local FileLock has been retired"
                        ),
                    )
                )
    return violations


def _psycopg_direct_aliases(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    psycopg_modules = {"psycopg"}
    connect_names: set[str] = set()
    conn_class_names: set[str] = set()
    pool_modules = {"psycopg_pool"}
    pool_class_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "psycopg":
                    psycopg_modules.add(alias.asname or alias.name)
                elif alias.name == "psycopg_pool":
                    pool_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "psycopg":
                for alias in node.names:
                    if alias.name == "connect":
                        connect_names.add(alias.asname or alias.name)
                    elif alias.name in {"Connection", "AsyncConnection"}:
                        conn_class_names.add(alias.asname or alias.name)
            elif node.module == "psycopg_pool":
                for alias in node.names:
                    if alias.name in {"ConnectionPool", "AsyncConnectionPool"}:
                        pool_class_names.add(alias.asname or alias.name)
    return psycopg_modules, connect_names, conn_class_names, pool_modules, pool_class_names


def _check_direct_psycopg_connect(repo: Path, source_root: Path) -> list[Violation]:
    allowed = (source_root / "db" / "pg_pool.py").resolve()
    violations: list[Violation] = []
    for path in _iter_source_files(source_root):
        if path.resolve() == allowed:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        (
            psycopg_modules,
            connect_names,
            conn_class_names,
            pool_modules,
            pool_class_names,
        ) = _psycopg_direct_aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_direct_connect = (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and (
                    (isinstance(func.value, ast.Name) and func.value.id in psycopg_modules)
                    or (isinstance(func.value, ast.Name) and func.value.id in conn_class_names)
                    or (
                        isinstance(func.value, ast.Attribute)
                        and func.value.attr in {"Connection", "AsyncConnection"}
                        and isinstance(func.value.value, ast.Name)
                        and func.value.value.id in psycopg_modules
                    )
                )
            ) or (isinstance(func, ast.Name) and func.id in connect_names)
            is_direct_pool = (
                isinstance(func, ast.Attribute)
                and func.attr in {"ConnectionPool", "AsyncConnectionPool"}
                and isinstance(func.value, ast.Name)
                and func.value.id in pool_modules
            ) or (isinstance(func, ast.Name) and func.id in pool_class_names)
            if is_direct_connect or is_direct_pool:
                violations.append(
                    Violation(
                        rule="no-direct-psycopg-connect",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message=(
                            "direct psycopg connection or pool creation "
                            "outside src/ai_novel/db/pg_pool.py"
                        ),
                        fix=(
                            "use PGPool.connection(), PGPool.transaction(), or "
                            "PGPool.advisory_lock() from ai_novel.db.pg_pool"
                        ),
                    )
                )
    return violations


def _project_manifest_aliases(tree: ast.AST) -> set[str]:
    names = {"ProjectManifest"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "ProjectManifest":
                    names.add(alias.asname or alias.name)
    return names


def _check_direct_manifest_validate_json(repo: Path, source_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for path in _iter_source_files(source_root):
        tree = _parse(path)
        if tree is None:
            continue
        manifest_names = _project_manifest_aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "model_validate_json"):
                continue
            owner = func.value
            is_manifest_owner = (
                isinstance(owner, ast.Name) and owner.id in manifest_names
            ) or (isinstance(owner, ast.Attribute) and owner.attr == "ProjectManifest")
            if is_manifest_owner:
                violations.append(
                    Violation(
                        rule="no-direct-manifest-validate-json",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message="ProjectManifest.model_validate_json() is forbidden in src/ai_novel/",
                        fix="use ProjectRepository from ai_novel.db.project_repo",
                    )
                )
    return violations


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
    docstring_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None) or []
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstring_ids.add(id(body[0].value))
    return docstring_ids


def _joined_str_text(node: ast.JoinedStr) -> str:
    return " ".join(
        part.value
        for part in node.values
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    )


def _check_direct_l2_documents_bypass(repo: Path, source_root: Path) -> list[Violation]:
    allowed_dir = (source_root / "memory").resolve()
    violations: list[Violation] = []
    for path in _iter_source_files(source_root):
        resolved = path.resolve()
        if resolved == allowed_dir or allowed_dir in resolved.parents:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        docstring_ids = _docstring_constant_ids(tree)
        reported_lines: set[int] = set()
        for node in ast.walk(tree):
            text: str | None = None
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstring_ids
            ):
                text = node.value
            elif isinstance(node, ast.JoinedStr):
                text = _joined_str_text(node)
            if text and _L2_DOCUMENTS_SQL_RE.search(text) and node.lineno not in reported_lines:
                reported_lines.add(node.lineno)
                violations.append(
                    Violation(
                        rule="no-direct-l2-documents-bypass",
                        path=_rel(repo, path),
                        line=node.lineno,
                        message="direct SQL access to l2_documents outside src/ai_novel/memory/",
                        fix=(
                            "use L2Store from ai_novel.memory.l2_store "
                            "(read/read_payload/write/directory_size_bytes); "
                            "do not query l2_documents directly outside the memory package"
                        ),
                    )
                )
    return violations


def check_invariants(root: Path | str | None = None) -> list[Violation]:
    """Return all invariant violations under ``root`` (defaults to this repo)."""
    repo = Path(root).resolve() if root is not None else REPO_ROOT
    source_root = repo / "src" / "ai_novel"
    violations: list[Violation] = []
    violations.extend(
        _check_single_definition(
            repo,
            allowed_path=source_root / "utils.py",
            names=EXTRACT_JSON_NAMES,
            rule="single-extract-json-source",
            message="duplicate extract_json implementation outside src/ai_novel/utils.py",
            fix="import extract_json from ai_novel.utils; do not redefine it",
        )
    )
    violations.extend(
        _check_single_definition(
            repo,
            allowed_path=source_root / "factory" / "quality_gate.py",
            names=QUALITY_GATE_NAMES,
            rule="single-quality-gate-source",
            message="duplicate quality-gate helper outside src/ai_novel/factory/quality_gate.py",
            fix="import the helper from ai_novel.factory.quality_gate; do not redefine it",
        )
    )
    violations.extend(_check_l2_store(repo))
    violations.extend(_check_commit_chapter(repo))
    violations.extend(_check_naive_datetime_now(repo, source_root))
    violations.extend(_check_no_sqlite3(repo, source_root))
    violations.extend(_check_no_filelock_import(repo, source_root))
    violations.extend(_check_direct_psycopg_connect(repo, source_root))
    violations.extend(_check_direct_manifest_validate_json(repo, source_root))
    violations.extend(_check_direct_l2_documents_bypass(repo, source_root))
    return sorted(violations, key=lambda v: (v.path, v.line, v.rule))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check structural invariants with stdlib AST.")
    parser.add_argument("root", nargs="?", default=str(REPO_ROOT), help="repository root to inspect")
    args = parser.parse_args(argv)
    violations = check_invariants(args.root)
    if not violations:
        print("check_invariants.py: 0 violations")
        return 0
    for violation in violations:
        print(str(violation), file=sys.stderr)
    print(f"check_invariants.py: {len(violations)} violation(s) found", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
