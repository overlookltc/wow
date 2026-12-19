import tempfile
from pathlib import Path

import pytest

from ai_novel.memory.vector_store import VectorStore


class TestVectorStore:
    @pytest.fixture
    def store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield VectorStore(Path(tmpdir))

    def test_add_and_count(self, store):
        assert store.count() == 0
        ids = store.add(
            ["hello world", "你好世界", "test"],
            [{"lang": "en"}, {"lang": "zh"}, {"lang": "en"}],
        )
        assert len(ids) == 3
        assert store.count() == 3

    def test_search_returns_results(self, store):
        store.add(["第一只猫在睡觉", "第二只猫在跑步", "一架宇宙飞船飞过"])
        results = store.search("猫", top_k=2)
        assert len(results) == 2
        assert all("score" in r for r in results)
        assert all("text" in r for r in results)

    def test_search_with_filter(self, store):
        store.add(
            ["cat sleeps", "dog runs", "spaceship flies"],
            [{"lang": "en", "type": "animal"}, {"lang": "en", "type": "animal"}, {"lang": "en", "type": "vehicle"}],
        )
        results = store.search("animal", top_k=5, filter_dict={"type": "vehicle"})
        assert len(results) >= 1
        assert any("spaceship" in r["text"] for r in results)
        animal_results = [r for r in results if "cat" in r["text"] or "dog" in r["text"]]
        assert len(animal_results) == 0

    def test_persistence(self, store):
        store.add(["persistent data"], [{"key": "value"}])
        assert store.count() == 1

        store2 = VectorStore(store.index_dir)
        assert store2.count() == 1
        results = store2.search("persistent")
        assert len(results) == 1
        assert results[0]["key"] == "value"

    def test_clear(self, store):
        store.add(["data"])
        assert store.count() == 1
        store.clear()
        assert store.count() == 0

    def test_rebuild_from(self, store):
        store.rebuild_from(
            ["new a", "new b"],
            [{"idx": 0}, {"idx": 1}],
        )
        assert store.count() == 2
        results = store.search("new")
        assert len(results) == 2

    def test_empty_search(self, store):
        results = store.search("anything")
        assert results == []

    def test_delete_by_ids(self, store):
        ids = store.add(["keep", "delete"])
        assert store.count() == 2
        store.delete_by_ids([ids[1]])
        assert store.count() == 1
        results = store.search("keep")
        assert len(results) == 1
        assert results[0]["text"] == "keep"
