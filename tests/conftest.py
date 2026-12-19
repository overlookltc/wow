import hashlib
import os

import numpy as np
import pytest

# Env vars that change runtime behavior or reach external services. Every test
# starts with none of them set; tests that need one set it via monkeypatch.
_SCRUBBED_ENV = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_MODEL",
    "EMBEDDING_LOCAL_MODEL",
    "AI_NOVEL_FAKE_LLM",
)


class _FakeSentenceTransformer:
    """Deterministic offline stand-in for SentenceTransformer in non-slow tests."""

    _dim = 64

    def encode(self, texts: str | list[str], normalize_embeddings: bool = True) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        rows = np.zeros((len(items), self._dim), dtype=np.float32)
        for i, text in enumerate(items):
            for ch in str(text):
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
def _isolated_db_state():
    """Clear DB connections and schema init caches before/after every test."""
    from ai_novel.db.connection import DBManager

    DBManager.close_all()
    yield
    DBManager.close_all()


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
