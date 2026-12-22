"""run-cycle cooldown text names a project only when one was returned."""
from unittest.mock import patch

from ai_novel.cli import main


def test_cooldown_without_project_does_not_print_none(pg_pool, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path / "workspace"))
    with patch(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_single_cycle",
        return_value={"status": "cooldown"},
    ):
        with patch("sys.argv", ["ai-novel", "run-cycle"]):
            main()
    assert capsys.readouterr().out.strip() == "Every in-window project is in cooldown."

    with patch(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_single_cycle",
        return_value={"status": "cooldown", "project_id": "aaa"},
    ):
        with patch("sys.argv", ["ai-novel", "run-cycle"]):
            main()
    assert capsys.readouterr().out.strip() == "Project 'aaa' in cooldown."
