"""The unused per-project user-store factory is not part of the API helpers."""
import ai_novel.api.dependencies as deps


def test_dependencies_does_not_expose_project_user_store():
    assert not hasattr(deps, "get_user_store")
