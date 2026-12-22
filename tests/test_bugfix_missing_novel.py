"""A novel id with no manifest must 404 and must not create databases."""
import os
from pathlib import Path

from fastapi.testclient import TestClient

from ai_novel.api.server import app


def test_missing_novel_current_routes_do_not_create_databases(pg_pool):
    workspace = Path(os.environ["AI_NOVEL_WORKSPACE"])
    client = TestClient(app)

    paths = [
        "/api/novels/missing_novel/choices/current",
        "/api/novels/missing_novel/choices/resolved",
        "/api/novels/missing_novel/polls/current",
        "/api/novels/missing_novel/polls/recent",
        "/api/novels/missing_novel/heat-ranking",
    ]
    statuses = [client.get(path).status_code for path in paths]

    assert statuses == [404, 404, 404, 404, 404]
    assert not (workspace / "missing_novel" / "missing_novel" / "novel.db").exists()
    assert not (workspace / "missing_novel" / "platform.db").exists()
    assert not (workspace / "missing_novel" / "novel.db").exists()
