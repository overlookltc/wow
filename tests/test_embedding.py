import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ai_novel.memory import embedding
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
        vec = encoder.encode(["hello"])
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
        a = encoder.encode(["a cat"])
        b = encoder.encode(["a kitten"])
        c = encoder.encode(["a spaceship"])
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


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("", (embedding.DEFAULT_LOCAL_MODEL, embedding.DEFAULT_LOCAL_MODEL_REVISION)),
        ("/models/custom", ("/models/custom", None)),
    ],
    ids=["default_is_pinned", "custom_is_not"],
)
def test_model_revision_is_pinned_for_the_default_model_only(monkeypatch, configured, expected):
    loaded = []
    fake = SimpleNamespace(SentenceTransformer=lambda name, revision=None: loaded.append((name, revision)) or object())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setattr(embedding, "_LOCAL_MODEL", None)
    monkeypatch.setenv("EMBEDDING_LOCAL_MODEL", configured)
    embedding._get_local_model()
    assert loaded == [expected]


def test_lock_file_installs_no_gpu_packages_on_linux():
    lock = tomllib.loads((Path(__file__).resolve().parents[1] / "uv.lock").read_text(encoding="utf-8"))
    names = {package["name"] for package in lock["package"]}
    assert not [name for name in names if name.startswith(("nvidia", "cuda", "triton"))]
    linux_torch = [
        package["version"]
        for package in lock["package"]
        if package["name"] == "torch" and any("linux" in wheel["url"] for wheel in package["wheels"])
    ]
    assert linux_torch and all(version.endswith("+cpu") for version in linux_torch)
