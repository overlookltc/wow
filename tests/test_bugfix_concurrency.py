"""PG concurrency invariants: reads avoid write transactions, single-connection vote tally."""
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.db.pg_pool import PGPool
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


def test_reader_counts_do_not_open_write_transactions(pg_pool, monkeypatch):
    create_project(
        "novel_a",
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 2, "total_published_words": 100},
    )
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO users (user_id, nickname, api_token) VALUES ('u1', '读者', 'tok_u1')"
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES ('u1', 'novel_a', 4)"
        )

    opened: list[bool] = []
    real_tx = PGPool.transaction.__func__

    def spy(cls):
        opened.append(True)
        return real_tx(cls)

    monkeypatch.setattr(PGPool, "transaction", classmethod(spy))
    body = TestClient(app).get("/api/novels/novel_a/stats").json()
    ranking = TestClient(app).get("/api/battle-ranking").json()
    assert body["data"]["total_readers"] == 1
    assert opened == []
    assert ranking["code"] == 0


class _Choice:
    def __init__(self, choice_id: str, project_id: str):
        self.choice_id = choice_id
        self.project_id = project_id


def test_weighted_vote_loads_progress_in_one_connection(pg_pool, monkeypatch):
    create_project("novel_a")
    with pg_pool.transaction() as conn:
        for user_id, chapter in (("u1", 10), ("u2", 10)):
            conn.execute(
                "INSERT INTO users (user_id, nickname, api_token) VALUES (%s, %s, %s)",
                (user_id, user_id, f"tok_{user_id}"),
            )
            conn.execute(
                "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (%s, 'novel_a', %s)",
                (user_id, chapter),
            )
        conn.execute(
            "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, chapter_title, question, options, status, deadline) "
            "VALUES ('choice_1', 'novel_a', 1, 'C1', 'Q?', '[]'::jsonb, 'active', NOW() + INTERVAL '1 day')"
        )
        for user_id in ("u1", "u2"):
            conn.execute(
                "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (%s, 'choice_1', 'opt_b', 'novel_a')",
                (user_id,),
            )

    orch = NovelOrchestrator(llm=None)
    checkouts = 0
    real_conn = PGPool.connection.__func__

    def spy(cls):
        nonlocal checkouts
        checkouts += 1
        return real_conn(cls)

    monkeypatch.setattr(PGPool, "connection", classmethod(spy))
    effective, winner = orch._resolve_plot_choice(_Choice("choice_1", "novel_a"))
    assert checkouts == 1
    assert (effective, winner) == (False, None)
