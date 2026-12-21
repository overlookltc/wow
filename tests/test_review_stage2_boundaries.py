"""Stage 2 regression tests: workspace boundaries, symlink isolation, canonical IDs."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli import main as cli_main
from ai_novel.db.connection import DBManager
from ai_novel.db.interact_repo import InteractRepository
from ai_novel.interact.models import CharacterCandidate, CharacterPoll, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.utils import (
    iter_safe_project_dirs,
    resolve_project_location,
    safe_join,
    validate_path_segment,
)


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _write_manifest(
    project_dir: Path,
    project_id: str | None = None,
    *,
    status: str = "serializing",
    current_chapter: int = 0,
    frequency_hours: int = 24,
) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    pid = project_id if project_id is not None else project_dir.name
    data = {
        "project_id": pid,
        "status": status,
        "title": f"Title-{project_dir.name}",
        "genre": "fantasy",
        "synopsis": "test",
        "tags": ["test"],
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        "schedule": {
            "frequency_hours": frequency_hours,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        "progress": {"current_chapter": current_chapter, "total_published_words": 0},
        "quality_gate": {},
    }
    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _run_cli(monkeypatch, capsys, argv: list[str]) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", argv)
    code = 0
    try:
        cli_main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _poll_options() -> list[PlotOption]:
    return [
        PlotOption(option_id="opt_a", label="A", title="Option A", description="", hint=""),
        PlotOption(option_id="opt_b", label="B", title="Option B", description="", hint=""),
    ]


# ── 1. Unified workspace/project gateway + Option A ─────────────────────────


def test_validate_path_segment_rejects_unsafe_and_overlong_names():
    for bad in ("", ".", "..", "a/b", "a\\b", "a\x00b", "é" * 65, "中" * 43):
        with pytest.raises(ValueError):
            validate_path_segment(bad, field_name="project_id")

    assert validate_path_segment("a" * 128, field_name="project_id") == "a" * 128
    assert validate_path_segment("中" * 42, field_name="project_id") == "中" * 42


def test_option_a_gateway_rejects_mismatch_corrupt_and_symlinks(tmp_path):
    ws = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    good = ws / "good"
    _write_manifest(good)

    mismatch = ws / "folder_a"
    _write_manifest(mismatch, "proj_a")

    corrupt = ws / "bad"
    corrupt.mkdir()
    (corrupt / "manifest.json").write_text("{corrupt", encoding="utf-8")

    outside_manifest = outside / "manifest.json"
    outside_manifest.write_text(
        json.dumps({
            "project_id": "symmanifest",
            "status": "serializing",
            "title": "Escaped",
            "genre": "g",
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
            "progress": {"current_chapter": 1},
        }),
        encoding="utf-8",
    )
    symmanifest = ws / "symmanifest"
    symmanifest.mkdir()
    (symmanifest / "manifest.json").symlink_to(outside_manifest)

    real = ws / "real"
    _write_manifest(real)
    alias = ws / "alias"
    alias.symlink_to(real, target_is_directory=True)

    assert resolve_project_location(ws, "good") == (good, "good")
    assert resolve_project_location(ws, "missing") is None
    # Option A: no alias lookup by manifest.project_id.
    assert resolve_project_location(ws, "proj_a") is None
    for bad_id in ("folder_a", "bad", "symmanifest", "alias"):
        with pytest.raises(ValueError):
            resolve_project_location(ws, bad_id)

    assert [p.name for p in iter_safe_project_dirs(ws)] == ["good", "real"]

    sched = TimeSlottedScheduler(ws)
    assert [m.project_id for m, _ in sched.discover_projects()] == ["good", "real"]
    invalid = sched.invalid_manifest_ids()
    assert {"folder_a", "bad", "symmanifest"}.issubset(set(invalid))
    cycle = sched.run_cycle(lambda _p: "{}")
    assert cycle["status"] == "error"
    assert "invalid manifest" in cycle["message"]


def test_api_and_cli_enforce_option_a_consistently(tmp_path, monkeypatch, capsys):
    ws = _workspace(tmp_path)
    _write_manifest(ws / "good", current_chapter=1)
    _write_manifest(ws / "folder_a", "proj_a", status="init")
    bad = ws / "bad"
    bad.mkdir()
    (bad / "manifest.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")

    client = TestClient(app)
    listed = client.get("/api/novels")
    assert listed.status_code == 200
    assert [n["project_id"] for n in listed.json()["data"]["novels"]] == ["good"]

    assert client.get("/api/novels/good/profile").status_code == 200
    assert client.get("/api/novels/proj_a/profile").status_code == 404
    mismatch_resp = client.get("/api/novels/folder_a/profile")
    assert mismatch_resp.status_code == 500
    assert mismatch_resp.json()["detail"] == "Invalid project manifest"
    bad_resp = client.get("/api/novels/bad/stats")
    assert bad_resp.status_code == 500
    assert bad_resp.json()["detail"] == "Invalid project manifest"

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "status"])
    assert code == 1
    combined = out + err
    assert "invalid manifest" in combined
    assert "folder_a" in combined and "bad" in combined

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "run-cycle"])
    assert code == 1
    assert "invalid manifest" in (out + err)

    # Strict rejection: no alias lookup and no DB creation.
    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "interact", "choices", "proj_a"])
    assert code == 1
    assert not (ws / "folder_a" / "novel.db").exists()

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "interact", "choices", "folder_a"])
    assert code == 1
    assert not (ws / "folder_a" / "novel.db").exists()

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "confirm", "folder_a"])
    assert code == 1
    assert json.loads((ws / "folder_a" / "manifest.json").read_text(encoding="utf-8"))["status"] == "init"

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "maintain", "folder_a"])
    assert code == 1
    assert "Error" in (out + err)

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "maintain", "bad"])
    assert code == 1
    assert "Error" in (out + err)
    assert "Traceback" not in err

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "delete", "proj_a", "--force"])
    assert code == 1
    assert (ws / "folder_a").exists()

    code, out, err = _run_cli(monkeypatch, capsys, ["ai-novel", "delete", "folder_a", "--force"])
    assert code == 0
    assert not (ws / "folder_a").exists()


def test_orchestrator_rejects_mismatched_and_symlink_manifests(tmp_path):
    ws = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    mismatch = ws / "folder_a"
    _write_manifest(mismatch, "proj_a")
    outside_manifest = outside / "manifest.json"
    outside_manifest.write_text(
        json.dumps({
            "project_id": "symproj",
            "status": "init",
            "title": "T",
            "genre": "g",
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
            "progress": {"current_chapter": 0},
        }),
        encoding="utf-8",
    )
    symproj = ws / "symproj"
    symproj.mkdir()
    (symproj / "manifest.json").symlink_to(outside_manifest)

    orch = NovelOrchestrator(ws, llm=lambda _p: "{}")
    for pid, proj_dir in (("folder_a", mismatch), ("symproj", symproj)):
        with pytest.raises(ValueError):
            orch._load_manifest(proj_dir)
        assert orch.confirm_project(pid)["status"] == "error"
        assert orch.config_project(pid)["status"] == "error"
        with pytest.raises(ValueError):
            orch.run_chapter_for_project(pid, 1)
        with pytest.raises(ValueError):
            orch.final_commit(pid, {})
        with pytest.raises(ValueError):
            orch.record_manual_chapter(pid)
        with pytest.raises(ValueError):
            orch._daily_maintenance(pid)
        with pytest.raises(ValueError):
            orch._auto_create_interactions(pid, 1, ChapterState(project_id=pid, chapter_seq=1))
        with pytest.raises(ValueError):
            orch._next_generation_time(pid)

    assert json.loads((mismatch / "manifest.json").read_text(encoding="utf-8"))["status"] == "serializing"
    assert json.loads(outside_manifest.read_text(encoding="utf-8"))["status"] == "init"


def test_auto_create_interactions_uses_own_project_schedule(tmp_path):
    ws = _workspace(tmp_path)
    own = ws / "own_project"
    _write_manifest(own, current_chapter=1, frequency_hours=12)
    _write_manifest(ws / "other_project", current_chapter=1, frequency_hours=168)
    orch = NovelOrchestrator(ws, llm=lambda _p: "{}")
    beat = BeatSheet(
        chapter_id="CH_001",
        chapter_title="Ch1",
        structural_role="SETUP",
        has_plot_choice=True,
        plot_choice={"question": "Q?", "option_a": "A", "option_b": "B"},
    )
    state = ChapterState(project_id="own_project", chapter_seq=1, n5_beat_sheet=beat)
    before = datetime.now(timezone.utc)
    orch._auto_create_interactions("own_project", 1, state)
    choices = InteractService(own).list_plot_choices("own_project")
    assert len(choices) == 1
    deadline = choices[0].deadline
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    delta_hours = (deadline - before).total_seconds() / 3600.0
    assert 6.0 <= delta_hours <= 20.0


# ── 2. P0-04 InteractStore traversal and ghost databases ────────────────────


def test_interact_store_workspace_rejects_traversal_missing_and_symlinks(tmp_path):
    ws = _workspace(tmp_path)
    good = ws / "proj1"
    _write_manifest(good)
    svc = InteractService(good)
    choice = svc.create_plot_choice("proj1", 1, "CH_001", "Q?", "", _poll_options())
    assert svc.get_plot_choice(choice.choice_id) is not None

    store = InteractStore(ws)
    with pytest.raises(ValueError):
        store.list_plot_choices("../escaped_dir")
    assert not (tmp_path / "escaped_dir").exists()
    assert not (tmp_path / "escaped_dir" / "novel.db").exists()

    with pytest.raises(ValueError):
        store.list_plot_choices("missing_proj")
    assert not (ws / "missing_proj").exists()

    alias = ws / "alias"
    alias.symlink_to(good, target_is_directory=True)
    with pytest.raises(ValueError):
        store.list_plot_choices("alias")

    assert len(store.list_plot_choices("proj1")) == 1


def test_interact_store_project_mode_rejects_mismatched_project_id(tmp_path):
    ws = _workspace(tmp_path)
    folder = ws / "folder_a"
    _write_manifest(folder, "canon_1")
    store = InteractStore(folder)
    with pytest.raises(ValueError):
        store.list_plot_choices("canon_1")
    with pytest.raises(ValueError):
        store.list_plot_choices("folder_a")

    service = InteractService(folder)
    with pytest.raises(ValueError):
        service.create_plot_choice("canon_1", 1, "CH_001", "Q?", "", _poll_options())
    assert not (ws / "canon_1").exists()
    assert not (folder / "novel.db").exists()
    assert not (ws / ".interact_index.json").exists()

    with pytest.raises(ValueError):
        InteractRepository(tmp_path / "missing_parent" / "nested" / "novel.db")
    assert not (tmp_path / "missing_parent").exists()


# ── 3. P0-06 symlink chapter isolation and battle-ranking DB isolation ──────


def test_chapter_routes_reject_symlinked_chapters_dir_and_files(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    secret = tmp_path / "secret.md"
    secret.write_text("---\ntitle: secret\n---\nSECRET_OUTSIDE_WORKSPACE", encoding="utf-8")

    project = ws / "novel1"
    _write_manifest(project, current_chapter=1)
    (project / "chapters").mkdir()
    (project / "chapters" / "CH_001.md").symlink_to(secret)

    client = TestClient(app, raise_server_exceptions=True)
    detail = client.get("/api/novels/novel1/chapters/1")
    assert detail.status_code == 404
    assert "SECRET_OUTSIDE_WORKSPACE" not in detail.text
    latest = client.get("/api/novels/novel1/chapters/latest")
    assert latest.status_code == 404
    listed = client.get("/api/novels/novel1/chapters")
    assert listed.status_code == 200
    assert listed.json()["data"]["chapters"] == []
    assert "SECRET_OUTSIDE_WORKSPACE" not in listed.text

    outside_chapters = tmp_path / "outside_chapters"
    outside_chapters.mkdir()
    (outside_chapters / "CH_001.md").write_text(
        "---\ntitle: leaked\n---\nLEAKED_CHAPTER_BODY", encoding="utf-8"
    )
    project2 = ws / "novel2"
    _write_manifest(project2, current_chapter=1)
    (project2 / "chapters").symlink_to(outside_chapters, target_is_directory=True)
    assert client.get("/api/novels/novel2/chapters/1").status_code == 404
    assert client.get("/api/novels/novel2/chapters/latest").status_code == 404
    listed2 = client.get("/api/novels/novel2/chapters")
    assert listed2.status_code == 200
    assert listed2.json()["data"]["chapters"] == []


def test_battle_ranking_skips_symlink_and_corrupt_project_dbs(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))

    good = ws / "good_novel"
    _write_manifest(good, current_chapter=1)
    InteractService(good).create_character_poll(
        "good_novel",
        "2026-W01",
        "Best?",
        [CharacterCandidate(candidate_id="c_good", name="GoodHero", role="lead", quote="")],
    )

    outside_db = tmp_path / "external.db"
    external_repo = InteractRepository(outside_db, ws / "platform.db")
    external_repo.save_character_poll(CharacterPoll(
        poll_id="cp_external",
        project_id="sym_novel",
        week_label="2026-W01",
        question="Fav?",
        description="",
        candidates=[CharacterCandidate(candidate_id="c_ext", name="ExternalHero", role="lead", quote="")],
        status="active",
    ))
    sym_novel = ws / "sym_novel"
    _write_manifest(sym_novel, current_chapter=1)
    (sym_novel / "novel.db").symlink_to(outside_db)

    bad = ws / "bad_novel"
    _write_manifest(bad, current_chapter=1)
    (bad / "novel.db").write_bytes(b"THIS IS NOT A VALID SQLITE DATABASE")

    response = TestClient(app, raise_server_exceptions=True).get("/api/battle-ranking")
    assert response.status_code == 200
    names = {item["name"] for item in response.json()["data"]["raw_ranking"]}
    assert "GoodHero" in names
    assert "ExternalHero" not in names


# ── 4. P1-14 non-ASCII token and overlong project id ────────────────────────


def _raw_asgi_get(path: str, token_bytes: bytes) -> tuple[int | None, Exception | None]:
    status_code: int | None = None
    caught: Exception | None = None
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"x-user-token", token_bytes),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]

    async def run():
        nonlocal caught
        try:
            await app(scope, receive, send)
        except Exception as exc:
            caught = exc

    asyncio.run(run())
    return status_code, caught


def test_non_ascii_token_returns_401_for_equal_and_unequal_lengths():
    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    token_len = len(created["api_token"])

    for token_bytes in (b"\xe9" * token_len, b"\xe9" * max(1, token_len - 5), b"\xe9" * (token_len + 7)):
        status_code, caught = _raw_asgi_get(f"/api/users/{uid}/interactions", token_bytes)
        assert caught is None, caught
        assert status_code == 401


def test_overlong_project_id_returns_400_not_500(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    long_id = "a" * 256
    client = TestClient(app, raise_server_exceptions=True)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    headers = {"X-User-Token": created["api_token"]}

    assert client.get(f"/api/novels/{long_id}/profile").status_code == 400
    assert client.get(f"/api/novels/{long_id}/chapters").status_code == 400
    assert client.get(f"/api/novels/{long_id}/stats").status_code == 400
    assert client.get(f"/api/novels/{long_id}/polls/current").status_code == 400
    assert client.post(
        f"/api/users/{uid}/progress",
        headers=headers,
        json={"project_id": long_id, "chapter_seq": 0, "percent": 0},
    ).status_code == 400
    assert client.get(f"/api/users/{uid}/progress/{long_id}", headers=headers).status_code == 400
    # A max-length segment is structurally valid and simply 404s when absent.
    assert client.get(f"/api/novels/{'a' * 128}/profile").status_code == 404


# ── 5. P1-15 / S3-6 chapter gating, filtering, sorting and read errors ──────


def test_chapter_routes_gate_by_manifest_filter_non_numeric_and_unify_ids(
    tmp_path, monkeypatch
):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    project = ws / "novel"
    _write_manifest(project, current_chapter=2)
    chapters = project / "chapters"
    chapters.mkdir()
    (chapters / "CH_001.md").write_text(
        "---\nchapter_id: FRONTMATTER_ID\ntitle: One\n---\nBody one", encoding="utf-8"
    )
    (chapters / "CH_002.md").write_text(
        "---\ntitle: Two\n---\nBody two", encoding="utf-8"
    )
    (chapters / "CH_003.md").write_text(
        "---\ntitle: Three\n---\nBody three", encoding="utf-8"
    )
    (chapters / "CH_extra.md").write_text(
        "---\ntitle: Extra\n---\nExtra body", encoding="utf-8"
    )

    client = TestClient(app, raise_server_exceptions=True)
    listed = client.get("/api/novels/novel/chapters")
    assert listed.status_code == 200
    items = listed.json()["data"]["chapters"]
    assert [c["seq"] for c in items] == [1, 2]
    assert [c["chapter_id"] for c in items] == ["CH_001", "CH_002"]

    latest = client.get("/api/novels/novel/chapters/latest")
    assert latest.status_code == 200
    assert latest.json()["data"]["seq"] == 2
    assert latest.json()["data"]["body"] == "Body two"

    one = client.get("/api/novels/novel/chapters/1")
    assert one.status_code == 200
    assert one.json()["data"]["chapter_id"] == items[0]["chapter_id"]
    assert one.json()["data"]["body"] == "Body one"

    assert client.get("/api/novels/novel/chapters/3").status_code == 404
    assert client.get("/api/novels/novel/chapters/4").status_code == 404


def test_chapter_read_errors_return_safe_http_errors(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    project = ws / "broken_chapter"
    _write_manifest(project, current_chapter=2)
    chapters = project / "chapters"
    chapters.mkdir()
    (chapters / "CH_001.md").write_text("---\ntitle: One\n---\nBody one", encoding="utf-8")
    (chapters / "CH_002.md").write_bytes(b"\xff\xfe\x00not utf8")

    client = TestClient(app, raise_server_exceptions=True)
    resp = client.get("/api/novels/broken_chapter/chapters/2")
    assert resp.status_code in (404, 500)
    listed = client.get("/api/novels/broken_chapter/chapters")
    assert listed.status_code in (404, 500)


# ── 6. S3-7 progress upper bound ─────────────────────────────────────────────


def test_progress_chapter_seq_upper_bound_returns_422(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(ws))
    client = TestClient(app, raise_server_exceptions=True)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    headers = {"X-User-Token": created["api_token"]}
    url = f"/api/users/{uid}/progress"

    for bad_seq in (2**63, 1_000_001, -1):
        resp = client.post(
            url,
            headers=headers,
            json={"project_id": "any_proj", "chapter_seq": bad_seq, "percent": 0},
        )
        assert resp.status_code == 422, (bad_seq, resp.status_code, resp.text)

    project = ws / "book"
    _write_manifest(project, current_chapter=1)
    ahead = client.post(
        url,
        headers=headers,
        json={"project_id": "book", "chapter_seq": 2, "percent": 0},
    )
    assert ahead.status_code == 400
    assert "exceeds published chapters" in ahead.json()["detail"]


# ── 7. S3-9 API documentation reflects the contracts ────────────────────────


def test_api_docs_reflect_option_a_and_validation_boundaries():
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / "docs" / "api.md").read_text(encoding="utf-8")
    assert "project_id == dir.name" in text
    assert "manifest.project_id" in text and "目录名" in text
    assert "validate_path_segment" in text
    assert "128" in text and "UTF-8" in text
    assert "超过已发布章节" in text and "400" in text
    assert "损坏" in text and "Invalid project manifest" in text and "500" in text
    assert "chapter_seq" in text and "1_000_000" in text


# ── 8. S6-8 mock interactions script rejects invalid targets ────────────────


def _run_mock_script(ws: Path, project_id: str) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["AI_NOVEL_WORKSPACE"] = str(ws)
    env["DEEPSEEK_API_KEY"] = ""
    env.pop("AI_NOVEL_FAKE_LLM", None)
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "create_mock_interactions.py"), project_id],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_create_mock_interactions_rejects_missing_and_invalid_projects(tmp_path):
    ws = _workspace(tmp_path)

    missing = _run_mock_script(ws, "nonexistent_proj")
    assert missing.returncode == 1
    assert "Error" in (missing.stdout + missing.stderr)
    assert not (ws / "nonexistent_proj").exists()
    assert not (ws / "nonexistent_proj" / "nonexistent_proj" / "novel.db").exists()

    bad = ws / "bad_proj"
    bad.mkdir()
    (bad / "manifest.json").write_text("{corrupt", encoding="utf-8")
    invalid = _run_mock_script(ws, "bad_proj")
    assert invalid.returncode == 1
    assert not (bad / "novel.db").exists()

    mismatch = ws / "folder_a"
    _write_manifest(mismatch, "proj_a")
    mismatched = _run_mock_script(ws, "folder_a")
    assert mismatched.returncode == 1
    assert not (mismatch / "novel.db").exists()

    valid = ws / "valid_proj"
    _write_manifest(valid)
    ok = _run_mock_script(ws, "valid_proj")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Created mock plot choice" in ok.stdout
    assert "Created mock character poll" in ok.stdout
    assert (valid / "novel.db").exists()
