"""Deleting a novel removes its PostgreSQL rows via ON DELETE CASCADE."""
from unittest.mock import patch

from ai_novel.cli import main
from tests._pg_helpers import create_project


def test_delete_clears_platform_rows_for_project(pg_pool, capsys):
    create_project("novel_a", status="serializing", title="夜航", genre="奇幻")
    create_project("novel_b", status="serializing", title="旧梦", genre="奇幻")
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO users (user_id, nickname, api_token) VALUES ('u1', '读者', 'tok_u1')"
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES ('u1', 'novel_a', 3)"
        )
        conn.execute(
            "INSERT INTO user_interactions (user_id, type, data) VALUES "
            "('u1', 'plot_choice', '{\"project_id\": \"novel_a\", \"choice_id\": \"c1\"}'::jsonb), "
            "('u1', 'plot_choice', '{\"project_id\": \"novel_b\", \"choice_id\": \"c2\"}'::jsonb)"
        )
        conn.execute(
            "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, chapter_title, question, options, status, deadline) "
            "VALUES ('c1', 'novel_a', 1, 'C1', 'Q?', '[]'::jsonb, 'active', NOW() + INTERVAL '1 day')"
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES ('u1', 'c1', 'opt_a', 'novel_a')"
        )
        conn.execute(
            "INSERT INTO character_polls (poll_id, project_id, week_label, question, candidates, status) "
            "VALUES ('p1', 'novel_a', '2026-W50', 'Q?', '[]'::jsonb, 'active')"
        )
        conn.execute(
            "INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id) VALUES ('u1', 'p1', 'cand', 'novel_a')"
        )

    with patch("sys.argv", ["ai-novel", "delete", "novel_a", "--force"]):
        main()
    output = capsys.readouterr().out
    assert "Error" not in output

    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM user_interactions WHERE data->>'project_id' = 'novel_a'").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM user_interactions WHERE data->>'project_id' = 'novel_b'").fetchone()["n"] == 1
        assert conn.execute("SELECT COUNT(*) AS n FROM plot_votes WHERE project_id = 'novel_a'").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM character_votes WHERE project_id = 'novel_a'").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM reading_progress WHERE project_id = 'novel_a'").fetchone()["n"] == 0
