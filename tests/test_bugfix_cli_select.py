"""Numeric confirm uses discover order, and a bare poll command prints usage."""
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from ai_novel.cli import main
from tests._pg_helpers import create_project


def test_confirm_number_selects_first_discovered_novel(pg_pool, monkeypatch, capsys):
    created = datetime(2026, 12, 1, tzinfo=timezone.utc)
    create_project("aaa_init", status="init", title="aaa_init", genre="奇幻", created_at=created)
    create_project("bbb", status="serializing", title="bbb", genre="奇幻", created_at=created)
    create_project("ccc", status="serializing", title="ccc", genre="奇幻", created_at=created)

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


def test_interact_poll_without_args_prints_usage(pg_pool, capsys):
    with patch("sys.argv", ["ai-novel", "interact", "poll"]):
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code != 0
    assert "required" in capsys.readouterr().err
