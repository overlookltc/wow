import numpy as np
import pytest

from ai_novel.memory.embedding import (
    _LocalEncoder,
    create_encoder,
    embed,
    encoder_dimension,
)


@pytest.mark.slow
class TestLocalEncoder:
    def test_encode_single_text(self):
        encoder = _LocalEncoder()
        vec = encoder.encode(["你好世界"])
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (1, encoder.dimension)
        assert np.allclose(np.linalg.norm(vec[0]), 1.0, atol=1e-4)

    def test_encode_multiple_texts(self):
        encoder = _LocalEncoder()
        vecs = encoder.encode(["hello", "你好世界", "test"])
        assert vecs.shape == (3, encoder.dimension)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)

    def test_semantic_similarity(self):
        encoder = _LocalEncoder()
        a = encoder.encode(["一只猫"])
        b = encoder.encode(["一只小猫"])
        c = encoder.encode(["宇宙飞船"])
        sim_ab = float(np.dot(a[0], b[0]))
        sim_ac = float(np.dot(a[0], c[0]))
        assert sim_ab > sim_ac, f"semantic similarity failed: cat-kitten={sim_ab:.3f} cat-spaceship={sim_ac:.3f}"

    def test_embed_convenience(self):
        vecs = embed(["测试"])
        assert vecs.shape == (1, encoder_dimension())


def test_create_encoder_is_always_local(monkeypatch):
    # Only the local model is supported; API-embedding env vars are ignored.
    monkeypatch.setenv("EMBEDDING_MODEL", "some-remote-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    assert isinstance(create_encoder(), _LocalEncoder)
