"""Tests for interact index with dynamic workspace resolution."""
import json

import pytest

from ai_novel.db.connection import DBManager


@pytest.fixture(autouse=True)
def close_db_after_each():
    yield
    DBManager.close_all()


def test_interact_index_uses_workspace_env(tmp_path, monkeypatch):
    """Index should resolve from AI_NOVEL_WORKSPACE env var."""
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.interact import index as idx
    # Force re-evaluation by calling the internal function
    idx.register_choice("ch_001", "proj1")
    assert (tmp_path / ".interact_index.json").exists()
    data = json.loads((tmp_path / ".interact_index.json").read_text(encoding="utf-8"))
    assert data["choices"]["ch_001"] == "proj1"


def test_get_choice_project_resolves_correctly(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.interact import index as idx
    idx.register_choice("ch_002", "proj2")
    assert idx.get_choice_project("ch_002") == "proj2"
    assert idx.get_choice_project("nonexistent") is None


def test_remove_project_drops_that_project_and_keeps_the_other(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.interact import index as idx

    idx.register_choice("ch_gone", "proj_gone")
    idx.register_choice("ch_stay", "proj_stay")
    idx.register_poll("poll_gone", "proj_gone")
    idx.register_poll("poll_stay", "proj_stay")

    idx.remove_project("proj_gone")

    data = json.loads((tmp_path / ".interact_index.json").read_text(encoding="utf-8"))
    assert data["choices"] == {"ch_stay": "proj_stay"}
    assert data["polls"] == {"poll_stay": "proj_stay"}
    assert idx.get_choice_project("ch_gone") is None
    assert idx.get_poll_project("poll_gone") is None
    assert idx.get_choice_project("ch_stay") == "proj_stay"
    assert idx.get_poll_project("poll_stay") == "proj_stay"


def test_get_poll_project_resolves_correctly(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.interact import index as idx
    idx.register_poll("poll_001", "proj3")
    assert idx.get_poll_project("poll_001") == "proj3"
    assert idx.get_poll_project("nonexistent") is None


def test_workspace_env_overrides_default_for_dependencies(tmp_path, monkeypatch):
    """get_workspace_root() should resolve to env var."""
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.api.dependencies import get_workspace_root
    assert get_workspace_root() == tmp_path.resolve()


def test_get_project_dir_or_400_in_temp_workspace(tmp_path, monkeypatch):
    """get_project_dir_or_400 should resolve under the temp workspace."""
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    from ai_novel.api.dependencies import get_project_dir_or_400
    result = get_project_dir_or_400("my_project")
    assert result == tmp_path.resolve() / "my_project"


def test_vote_routes_find_project_in_temp_workspace(tmp_path, monkeypatch):
    """Choice vote route should find project via interact index in temp workspace."""
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))

    # Setup project
    project_dir = tmp_path / "proj1"
    project_dir.mkdir()
    (project_dir / "manifest.json").write_text(
        json.dumps({"project_id": "proj1"}), encoding="utf-8"
    )

    from ai_novel.interact.service import InteractService
    from ai_novel.interact.models import PlotOption
    from ai_novel.interact import index as idx

    svc = InteractService(project_dir)
    opts = [PlotOption(option_id="a", label="A", title="方案A", description="", hint="")]
    choice = svc.create_plot_choice("proj1", 1, "第一章", "选什么？", "", opts)

    # Register in index
    idx.register_choice(choice.choice_id, "proj1")

    # Verify lookup
    found_project = idx.get_choice_project(choice.choice_id)
    assert found_project == "proj1"
