import hashlib
import os

import numpy as np
import pytest

from ai_novel.memory.embedding import _QUERY_INSTRUCTION

# Env vars that change runtime behavior or reach external services. Every test
# starts with none of them set; tests that need one set it via monkeypatch.
_SCRUBBED_ENV = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MAX_TOKENS",
    "EMBEDDING_LOCAL_MODEL",
    "AI_NOVEL_FAKE_LLM",
)


class _FakeSentenceTransformer:
    """Deterministic offline stand-in for SentenceTransformer in non-slow tests."""

    _dim = 384

    def encode(self, texts: str | list[str], normalize_embeddings: bool = True) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        rows = np.zeros((len(items), self._dim), dtype=np.float32)
        for i, text in enumerate(items):
            # Like the real model, put a search next to the passage it asks for.
            for ch in str(text).removeprefix(_QUERY_INSTRUCTION):
                bucket = int.from_bytes(hashlib.blake2b(ch.encode("utf-8"), digest_size=2).digest(), "little") % self._dim
                rows[i, bucket] += 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(rows[i]))
                if norm > 0:
                    rows[i] /= norm
        return rows[0] if single else rows

    def get_embedding_dimension(self) -> int:
        return self._dim

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim


@pytest.fixture(autouse=True)
def _fake_embeddings_for_fast_tests(request, monkeypatch):
    if request.node.get_closest_marker("slow"):
        return
    monkeypatch.setattr("ai_novel.memory.embedding._LOCAL_MODEL", _FakeSentenceTransformer())
    monkeypatch.setattr("ai_novel.memory.embedding._ENCODER_CACHE", None)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """Keep tests hermetic: no real API keys, no writes into the repo's workspace/.

    - The real .env is never loaded (cli.main() would otherwise load it).
    - AI_NOVEL_WORKSPACE points at a per-test temp dir; monkeypatch restores it
      afterwards, so tests that assign os.environ directly can't leak into others.
    """
    for key in _SCRUBBED_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setattr("ai_novel.cli._ENV_FILE", tmp_path / "no.env")
    yield
    # Drop values a test assigned via os.environ directly; monkeypatch's own undo
    # (which runs after this) then restores whatever existed before the test.
    for key in _SCRUBBED_ENV:
        os.environ.pop(key, None)


def register_users(root, *user_ids: str) -> None:
    """Create readers the way the API does, so votes are not anonymous inserts."""
    from ai_novel.user.models import User
    from ai_novel.user.store import UserStore

    store = UserStore(root)
    for user_id in user_ids:
        store.save_user(User(user_id=user_id))


class MockLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.call_count = 0

    def invoke(self, prompt: str) -> str:
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
            self.call_count += 1
            return resp
        return "{}"

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


@pytest.fixture
def mock_llm():
    return MockLLM()


# ── PostgreSQL 16 + pgvector test fixtures (Stage P1+) ─────────────────────
_TRUNCATE_ALL_SQL = (
    "TRUNCATE TABLE users, projects, scheduler_config RESTART IDENTITY CASCADE"
)


def assert_safe_test_database_url(raw_url: str) -> str:
    """Validate that ``raw_url`` points to an isolated test database."""
    from ai_novel.db.pg_pool import normalize_pg_url, parse_database_name

    normalized = normalize_pg_url(raw_url)
    db_name = parse_database_name(normalized)
    if "test" not in db_name.lower():
        raise RuntimeError(
            f"Refusing to run PG tests against non-test database {db_name!r}. "
            "Set TEST_DATABASE_URL to a database whose name contains 'test'."
        )
    return normalized


def _resolve_test_database_url() -> str:
    if "TEST_DATABASE_URL" in os.environ:
        raw = os.environ["TEST_DATABASE_URL"]
    else:
        port = os.environ.get("PG_PORT", "5432")
        raw = f"postgresql://ai_novel:ai_novel@127.0.0.1:{port}/ai_novel_test"
    return assert_safe_test_database_url(raw)


@pytest.fixture(scope="session")
def pg_test_url() -> str:
    return _resolve_test_database_url()


@pytest.fixture(scope="session")
def pg_schema(pg_test_url: str):
    """Apply Alembic migrations once per session against TEST_DATABASE_URL."""
    from ai_novel.db.pg_pool import PGPool

    PGPool.ensure_schema(pg_test_url)
    PGPool.configure(pg_test_url, min_size=1, max_size=4)
    try:
        yield pg_test_url
    finally:
        PGPool.close()


@pytest.fixture()
def pg_pool(pg_schema: str):
    """Provide a configured PGPool and truncate all tables after each test."""
    from ai_novel.db.pg_pool import PGPool

    if not PGPool.is_configured():
        PGPool.configure(pg_schema, min_size=1, max_size=4)
    try:
        yield PGPool
    finally:
        if not PGPool.is_configured():
            PGPool.configure(pg_schema, min_size=1, max_size=4)
        with PGPool.transaction() as conn:
            conn.execute(_TRUNCATE_ALL_SQL)


@pytest.fixture(autouse=True)
def _quiet_self_check(request, monkeypatch):
    """Answer the self-check with "nothing to fix" so scripted LLMs need one reply per agent.

    The step still runs in every graph. Tests marked ``self_check`` use their own LLM for it.
    """
    if "self_check" not in request.keywords:
        monkeypatch.setattr("ai_novel.agents.nodes._ask_self_check", lambda _llm, _prompt: '{"problems": [], "edits": []}')
