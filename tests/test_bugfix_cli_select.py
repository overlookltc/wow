"""Numeric confirm uses discover order, and a bare poll command prints usage."""
import json
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from ai_novel.cli import main
from ai_novel.models import ProjectManifest


def _novel(workspace, project_id: str, status: str) -> None:
    folder = workspace / project_id
    folder.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id=project_id,
        status=status,
        title=project_id,
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def test_confirm_number_selects_first_discovered_novel(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    _novel(workspace, "aaa_init", "init")
    _novel(workspace, "bbb", "serializing")
    _novel(workspace, "ccc", "serializing")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))

    def _no_menu(*_args, **_kwargs):
        raise AssertionError("menu opened")

    monkeypatch.setattr("builtins.input", _no_menu)
    with patch("sys.argv", ["ai-novel", "confirm", "1"]):
        main()
    out = capsys.readouterr().out
    assert "Project 'aaa_init' confirmed" in out
    assert "Invalid index" not in out

    with patch("sys.argv", ["ai-novel", "confirm", "ccc"]):
        main()
    assert "Project 'ccc' confirmed" in capsys.readouterr().out


def test_interact_poll_without_args_prints_usage(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path / "workspace"))
    with patch("sys.argv", ["ai-novel", "interact", "poll"]):
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code != 0
    assert "required" in capsys.readouterr().err
