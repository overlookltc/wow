import os

import pytest

# Env vars that change runtime behavior or reach external services. Every test
# starts with none of them set; tests that need one set it via monkeypatch.
_SCRUBBED_ENV = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_MODEL",
    "EMBEDDING_LOCAL_MODEL",
    "AI_NOVEL_FAKE_LLM",
)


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
