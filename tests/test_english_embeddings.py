"""The English embedding model: its migration, the time before a re-index, and the re-index command."""
from __future__ import annotations

import logging
import sys

import numpy as np
import psycopg
import pytest
from alembic import command as alembic_command

from ai_novel import cli
from ai_novel.db.pg_pool import DEFAULT_VECTOR_DIM, PGPool
from ai_novel.memory import embedding
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.l3_index import L3Index
from ai_novel.memory.vector_store import VectorStore
from tests._pg_helpers import create_chapter, create_project
from tests.test_chapter_retry import N4, N8_PASS, N9_PASS, N10, RecordingLLM, draft, new_project
from tests.test_pg_stage1_infra import _alembic_config

BEFORE = "0003_english_project_defaults"
PASSAGES = "SELECT chapter_seq, partition, content, metadata, embedding IS NULL AS empty FROM l3_chunks ORDER BY id"


def _write(orch, pid: str, seq: int) -> None:
    orch.llm = RecordingLLM([N4, *draft(f"Nora counts the boats in the harbor on day {seq}."), N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))


def _passages() -> list[dict]:
    with PGPool.connection() as conn:
        return conn.execute(PASSAGES).fetchall()


def _forget_vectors() -> None:
    with PGPool.transaction() as conn:
        conn.execute("UPDATE l3_chunks SET embedding = NULL")


def _reindex(monkeypatch, pg_test_url: str, *argv: str) -> int:
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "reindex", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


# ── migration ─────────────────────────────────────────────────────────

def test_migration_keeps_the_passages_and_empties_their_vectors(pg_pool):
    create_project("book")
    VectorStore("book").add(["Nora counts the boats."], [{"chapter_id": "CH_001"}])
    [before] = _passages()
    config = _alembic_config(pg_pool._dsn)
    url = config.attributes["database_url"]
    PGPool.close()
    try:
        for revision, size in ((BEFORE, 512), ("head", DEFAULT_VECTOR_DIM)):
            (alembic_command.downgrade if revision == BEFORE else alembic_command.upgrade)(config, revision)
            PGPool.configure(url, min_size=1, max_size=2)
            assert PGPool.verify_vector_dimension(size) == size
            assert _passages() == [{**before, "empty": True}]
            with PGPool.connection() as conn:
                index = conn.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'idx_l3_chunks_embedding_hnsw'").fetchone()
            assert "vector_ip_ops" in index["indexdef"]
            PGPool.close()
    finally:
        PGPool.close()
        PGPool.ensure_schema(url)


# ── between the migration and the re-index ────────────────────────────

def test_book_goes_on_without_vectors_and_says_so(pg_pool, pg_test_url, monkeypatch, caplog):
    orch, pid = new_project()
    _write(orch, pid, 1)
    assert "reindex" not in caplog.text
    indexed = _passages()
    _forget_vectors()
    assert L3Builder(pid).search("boats") == []

    with caplog.at_level(logging.WARNING):
        _write(orch, pid, 2)
    assert f"ai-novel reindex {pid}" in caplog.text
    assert [row["empty"] for row in _passages() if row["chapter_seq"] == 1] == [True] * len(indexed)
    assert not any(row["empty"] for row in _passages() if row["chapter_seq"] == 2)

    caplog.clear()
    assert _reindex(monkeypatch, pg_test_url, pid) == 0
    PGPool.configure(pg_test_url, min_size=1, max_size=4)
    assert [row for row in _passages() if row["chapter_seq"] == 1] == indexed
    assert {hit["chapter_seq"] for hit in L3Builder(pid).search("boats")} == {1, 2}
    with caplog.at_level(logging.WARNING):
        _write(orch, pid, 3)
    assert "reindex" not in caplog.text


# ── the command ───────────────────────────────────────────────────────

def test_reindex_all_goes_on_past_a_broken_book(pg_pool, pg_test_url, monkeypatch, capsys):
    for pid in ("a", "b", "c"):
        create_chapter(pid, 1, content=f"Nora reads the ledger of book {pid} by the window.")
    create_chapter("c", 2, content="A draft that nobody has read yet.", status="draft")
    real = L3Builder.rebuild_published

    def rebuild(self, conn=None):
        if self.project_id == "b":
            raise ValueError("damaged record")
        return real(self, conn=conn)

    monkeypatch.setattr(L3Builder, "rebuild_published", rebuild)
    assert _reindex(monkeypatch, pg_test_url, "--all") == 1
    out, err = capsys.readouterr()
    assert "Reindexed a: 1 chapter." in out and "Reindexed c: 1 chapter." in out
    assert "could not reindex b: damaged record" in err
    PGPool.configure(pg_test_url, min_size=1, max_size=4)
    assert [L3Builder(pid).count() for pid in ("a", "b", "c")] == [1, 0, 1]


def test_failed_reindex_keeps_the_old_index(pg_pool, monkeypatch):
    create_chapter("a", 1, content="Nora reads the ledger by the window.")
    L3Builder("a").rebuild_published()
    before = _passages()
    monkeypatch.setattr(L3Builder, "index_chapter", lambda *args, **kwargs: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        L3Builder("a").rebuild_published()
    assert _passages() == before != []


def test_reindex_leaves_a_book_that_is_being_written(pg_pool, pg_test_url, monkeypatch, capsys):
    create_chapter("a", 1, content="Nora reads the ledger by the window.")
    with psycopg.connect(pg_test_url, autocommit=True) as writer:
        writer.execute("SELECT pg_advisory_lock(hashtextextended('project:a', 0))")
        assert _reindex(monkeypatch, pg_test_url, "a") == 1
    assert "another cycle is running" in capsys.readouterr().err
    assert _reindex(monkeypatch, pg_test_url, "a") == 0
    assert _reindex(monkeypatch, pg_test_url, "nobody") == 1


def test_reindex_leaves_keyword_documents_alone(pg_pool):
    create_chapter("a", 1, content="Nora reads the ledger by the window.")
    L3Index("a").add_document("archive", "note-1", "an old keyword document")
    assert L3Builder("a").missing_vectors() == 0
    L3Builder("a").rebuild_published()
    assert [row["partition"] for row in _passages()] == ["archive", "prose"]


# ── what is encoded ───────────────────────────────────────────────────

@pytest.mark.parametrize(("model", "prefixed"), [("", True), ("/models/custom", False)])
def test_only_the_search_text_carries_the_instruction(pg_pool, monkeypatch, model, prefixed):
    encoded: list[str] = []

    class Encoder:
        dimension = DEFAULT_VECTOR_DIM

        def encode(self, texts):
            encoded.extend(texts)
            return np.ones((len(texts), DEFAULT_VECTOR_DIM), dtype=np.float32)

    monkeypatch.setenv("EMBEDDING_LOCAL_MODEL", model)
    monkeypatch.setattr("ai_novel.memory.vector_store.create_encoder", Encoder)
    create_project("book")
    store = VectorStore("book")
    store.add(["Nora counts the boats."])
    store.search("boats")
    assert encoded == ["Nora counts the boats.", embedding._QUERY_INSTRUCTION + "boats" if prefixed else "boats"]


def test_long_paragraphs_are_cut_between_sentences_and_words():
    sentence = "Mr. Hale met Dr. Ames at 9.30 a.m. on St. Mary Street and paid $4.50. "
    chunks = L3Builder._chunk_text(sentence * 40)
    assert len(chunks) > 3 and all(chunk.rstrip().endswith("$4.50.") for chunk in chunks)
    endless = "and then the tide came in over the stones " * 60
    chunks = L3Builder._chunk_text(endless)
    assert len(chunks) > 2 and max(map(len, chunks)) <= 800
    assert " ".join(" ".join(chunks).split()) == endless.strip()


@pytest.mark.slow
def test_model_finds_an_english_passage_from_other_words():
    encoder = embedding.create_encoder()
    assert encoder.dimension == DEFAULT_VECTOR_DIM
    passages = [
        "She worked the pin out of the notice, folded it, and slipped it into her bag.",
        "The ferry had stopped running for the winter, and the harbor was full of ice.",
        "He turned the key twice and said he had never gone back inside that night.",
    ]
    vectors = encoder.encode(passages)
    for query, expected in (("a poster is taken off a wall", 0), ("boats in cold weather", 1), ("a man explains how he locked up", 2)):
        assert int(np.argmax(vectors @ encoder.encode([embedding.query_text(query)])[0])) == expected
