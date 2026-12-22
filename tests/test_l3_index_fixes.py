"""L3 index fixes (review task 5): deletes, id reuse, idempotent re-index, filtered search, dims."""
from unittest.mock import patch

import numpy as np
import pytest

from ai_novel.memory.embedding import _QUERY_INSTRUCTION
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.vector_store import VectorStore
from tests._pg_helpers import create_project

DIM = 384


class OneHotEncoder:
    """Each distinct text gets its own basis vector, so a query for text X
    matches exactly X — any vector/metadata misalignment shows up directly."""

    def __init__(self):
        self.slots: dict[str, int] = {}

    def encode(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.removeprefix(_QUERY_INSTRUCTION)
            out[i, self.slots.setdefault(t, len(self.slots))] = 1.0
        return out

    @property
    def dimension(self):
        return DIM


@pytest.fixture(autouse=True)
def fake_encoder():
    enc = OneHotEncoder()
    with patch("ai_novel.memory.vector_store.create_encoder", return_value=enc), \
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=DIM):
        yield enc


def _rows(pg_pool, project_id: str):
    with pg_pool.connection() as conn:
        return conn.execute(
            "SELECT id, partition, doc_id, chapter_seq, content, metadata "
            "FROM l3_chunks WHERE project_id = %s ORDER BY id ASC",
            (project_id,),
        ).fetchall()


def top1(store, text, **filt):
    res = store.search(text, top_k=1, filter_dict=filt or None)
    return res[0]["text"] if res else None


def test_delete_by_ids_removes_the_right_vectors(pg_pool):
    create_project("p_l3")
    store = VectorStore("p_l3")
    ids = store.add([f"t{i}" for i in range(6)])
    store.delete_by_ids([ids[1]])
    store.delete_by_ids([ids[3], ids[4]])  # second delete: ids no longer equal positions
    assert store.count() == 3
    for t in ("t0", "t2", "t5"):
        assert top1(store, t) == t
    assert {r["content"] for r in _rows(pg_pool, "p_l3")} == {"t0", "t2", "t5"}


def test_ids_not_reused_after_reload(pg_pool):
    create_project("p_l3")
    store = VectorStore("p_l3")
    ids = store.add(["a", "b", "c"])
    store.delete_by_ids([ids[0]])
    reloaded = VectorStore("p_l3")
    new_id = reloaded.add(["d"])[0]
    existing_ids = {r["id"] for r in _rows(pg_pool, "p_l3") if r["content"] != "d"}
    assert new_id not in existing_ids
    assert new_id > max(ids)
    assert top1(reloaded, "c") == "c" and top1(reloaded, "d") == "d"


def test_filtered_search_finds_matches_beyond_top_k(pg_pool):
    create_project("p_l3")
    store = VectorStore("p_l3")
    store.add([f"n{i}" for i in range(20)], [{"tag": "noise"} for _ in range(20)])
    store.add(["needle"], [{"tag": "rare"}])
    # Query an unrelated text: "needle" is not among the top 2*top_k by score.
    res = store.search("n0", top_k=1, filter_dict={"tag": "rare"})
    assert [r["text"] for r in res] == ["needle"]


def test_reindexing_a_chapter_replaces_its_entries(pg_pool):
    create_project("p_l3")
    builder = L3Builder("p_l3")
    prose_v1 = "第一版正文。" * 20
    prose_v2 = "第二版正文。" * 20
    builder.index_chapter("CH_001", prose_v1)
    builder.index_chapter("CH_002", "别的章节内容。" * 20)
    n_ch2 = sum(1 for r in _rows(pg_pool, "p_l3") if r["metadata"].get("chapter_id") == "CH_002")

    builder.index_chapter("CH_001", prose_v2)
    builder.index_chapter("CH_001", prose_v2)

    ch1 = [r for r in _rows(pg_pool, "p_l3") if r["metadata"].get("chapter_id") == "CH_001"]
    assert ch1 and all("第二版" in r["content"] for r in ch1)
    assert len(ch1) == len({r["content"] for r in ch1})  # no duplicates
    assert sum(1 for r in _rows(pg_pool, "p_l3") if r["metadata"].get("chapter_id") == "CH_002") == n_ch2


def test_local_encoder_dimension_comes_from_model():
    from ai_novel.memory import embedding

    class NewAPI:  # sentence-transformers >= 6
        def get_embedding_dimension(self):
            return 768

    class OldAPI:
        def get_sentence_embedding_dimension(self):
            return 384

    for model, dim in ((NewAPI(), 768), (OldAPI(), 384)):
        with patch.object(embedding, "_get_local_model", return_value=model):
            assert embedding._LocalEncoder().dimension == dim
