"""Follow-up regression tests for historical review batch 3 notes."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli import main as cli_main
from ai_novel.cli_wizard import _extract_json
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import BeatSheet, ChapterState, ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.utils import resolve_project_location


def _manifest(project_id: str, **overrides) -> ProjectManifest:
    data = dict(
        project_id=project_id,
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 0, "total_published_words": 0},
    )
    data.update(overrides)
    return ProjectManifest(**data)


def _write_manifest(project_dir: Path, manifest: ProjectManifest) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )


# ── 1. _extract_json skips scalar-array prefixes ────────────────────────────


def test_extract_json_prefers_objects_over_scalar_array_prefixes():
    assert _extract_json('[1] Result: {"options": ["A"]}') == {"options": ["A"]}
    assert _extract_json('Note [1] {"a": 1}') == {"a": 1}
    assert _extract_json("[1, 2]") == [1, 2]
    assert _extract_json('[{"type": "mentor"}]') == [{"type": "mentor"}]
    assert _extract_json("[[{\"a\": 1}]]") == [[{"a": 1}]]
    assert _extract_json("[1, 2] then [3, 4]") == [1, 2]
    assert _extract_json("[]") == []
    assert _extract_json("no json [x]") is None


# ── 2. Duplicate manifest.project_id ambiguity ──────────────────────────────


def test_duplicate_manifest_project_id_raises_and_direct_dirs_remain_usable(
    tmp_path, monkeypatch, capsys
):
    workspace = tmp_path / "workspace"
    dir_a = workspace / "dir_a"
    dir_b = workspace / "dir_b"
    _write_manifest(dir_a, _manifest("dup", title="A"))
    _write_manifest(dir_b, _manifest("dup", title="B"))

    with pytest.raises(ValueError) as exc_info:
        resolve_project_location(workspace, "dup")
    message = str(exc_info.value)
    assert "ambiguous project_id" in message
    assert "dir_a" in message and "dir_b" in message

    resolved_a = resolve_project_location(workspace, "dir_a")
    resolved_b = resolve_project_location(workspace, "dir_b")
    assert resolved_a is not None and resolved_a[0].name == "dir_a" and resolved_a[1] == "dup"
    assert resolved_b is not None and resolved_b[0].name == "dir_b" and resolved_b[1] == "dup"

    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    client = TestClient(app)
    response = client.get("/api/novels/dup/stats")
    assert response.status_code == 400

    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr(sys, "argv", ["ai-novel", "interact", "choices", "dup"])
    with pytest.raises(SystemExit) as exited:
        cli_main()
    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "Error" in captured.err and "ambiguous project_id" in captured.err
    assert not (dir_a / "novel.db").exists()
    assert not (dir_b / "novel.db").exists()


# ── 3. Orchestrator reader interactions use canonical project IDs ───────────


def test_auto_create_interactions_uses_canonical_id_and_project_dir(tmp_path):
    workspace = tmp_path / "workspace"
    folder = workspace / "folder_a"
    _write_manifest(folder, _manifest("proj_a", title="Book A", progress={"current_chapter": 5}))
    orch = NovelOrchestrator(workspace, llm=None)
    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="setup",
        has_plot_choice=True,
        plot_choice_hint="关键抉择",
    )
    state = ChapterState(project_id="proj_a", chapter_seq=1, n5_beat_sheet=beat)

    orch._auto_create_interactions("folder_a", 1, state)
    svc = InteractService(folder)
    choices = svc.list_plot_choices("proj_a")
    assert len(choices) == 1
    assert choices[0].project_id == "proj_a"
    assert choices[0].question == "关键抉择"
    assert svc.list_plot_choices("folder_a") == []

    # Idempotent on retry, and canonical id input resolves back to folder_a.
    orch._auto_create_interactions("folder_a", 1, state)
    assert len(svc.list_plot_choices("proj_a")) == 1

    state2 = ChapterState(project_id="proj_a", chapter_seq=2, n5_beat_sheet=beat)
    orch._auto_create_interactions("proj_a", 2, state2)
    choices = svc.list_plot_choices("proj_a")
    assert len(choices) == 2
    assert all(c.project_id == "proj_a" for c in choices)


def test_apply_reader_decisions_reads_canonical_choices_and_polls(tmp_path):
    from tests.conftest import register_users

    workspace = tmp_path / "workspace"
    folder = workspace / "folder_a"
    _write_manifest(folder, _manifest("proj_a", title="Book A", progress={"current_chapter": 5}))
    svc = InteractService(folder)
    choice = svc.create_plot_choice(
        "proj_a",
        1,
        "CH_001",
        "Q?",
        "",
        [
            PlotOption(option_id="opt_a", label="A", title="Option A", description="", hint="→ A"),
            PlotOption(option_id="opt_b", label="B", title="Option B", description="", hint="→ B"),
        ],
    )
    poll = svc.create_character_poll(
        "proj_a",
        "2026-W01",
        "Who?",
        [
            CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote=""),
            CharacterCandidate(candidate_id="c2", name="Su", role="配角", quote=""),
        ],
    )
    register_users(workspace, "u1", "u2")
    svc.vote_character_poll("u1", poll.poll_id, "c1")
    svc.vote_character_poll("u2", poll.poll_id, "c1")

    orch = NovelOrchestrator(workspace, llm=None)
    state = ChapterState(project_id="proj_a", chapter_seq=2)
    orch._apply_reader_decisions("folder_a", 2, state)

    closed = svc.get_plot_choice(choice.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == "opt_a"
    ctx = state.n4_narrative_decision.get("reader_context", {})
    assert ctx["previous_choice"]["question"] == "Q?"
    assert ctx["previous_choice"]["winner"] == "Option A"
    assert ctx["character_popularity"]["top"] == [
        {"name": "Lin", "role": "主角", "votes": 2}
    ]


def test_app_reader_interactions_fail_safely_for_missing_or_invalid_ids(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    orch = NovelOrchestrator(workspace, llm=None)
    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="setup",
        has_plot_choice=True,
        plot_choice_hint="Q?",
    )

    state = ChapterState(project_id="missing", chapter_seq=2)
    with pytest.raises(ValueError):
        orch._apply_reader_decisions("missing", 2, state)
    with pytest.raises(ValueError):
        orch._apply_reader_decisions("../escape", 2, state)
    assert not (workspace / "missing").exists()
    assert not (tmp_path / "escape").exists()

    state2 = ChapterState(project_id="missing", chapter_seq=1, n5_beat_sheet=beat)
    with pytest.raises(ValueError):
        orch._auto_create_interactions("missing", 1, state2)
    with pytest.raises(ValueError):
        orch._auto_create_interactions("../escape", 1, state2)
    assert not (workspace / "missing").exists()
    assert not (workspace / "missing" / "novel.db").exists()
