"""Chinese-only fallback search must recall a chapter and keep Latin tokens."""
from ai_novel.memory.l3_index import L3Index, _normalize_tokens
from tests._pg_helpers import create_project


def test_chinese_query_recalls_chapter_and_latin_tokens_still_match(pg_pool):
    query = "雨夜旧伞"
    tokens = _normalize_tokens(query)
    assert tokens, "Chinese query tokenized to an empty list"

    create_project("p_l3_zh")
    index = L3Index("p_l3_zh")
    index.add_document("prose_archive", "CH_001", "雨夜旧伞下重逢")
    index.add_document("prose_archive", "CH_002", "晴天海边散步")
    index.add_document("prose_archive", "CH_010", "chapter 42 night market")

    chinese_hits = index.search("prose_archive", query)
    assert [doc["doc_id"] for doc in chinese_hits] == ["CH_001"]

    latin_hits = index.search("prose_archive", "night 42")
    assert [doc["doc_id"] for doc in latin_hits] == ["CH_010"]
