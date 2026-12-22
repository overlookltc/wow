"""Stage P4-3 PG tests: VectorStore (pgvector), L3Index, L3Builder, and ContextAssembly."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.embedding import encoder_dimension
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.l3_index import L3Index
from ai_novel.memory.vector_store import VectorStore
from ai_novel.models import AMSDocument, ChapterSummary, KeyEvent, ProjectManifest


def _create_project(project_id: str = "book_p4_l3") -> str:
    manifest = ProjectManifest(
        project_id=project_id,
        status="serializing",
        title="L3 测试书",
        genre="fantasy",
        created_at=datetime.now(timezone.utc),
    )
    ProjectRepository().create(manifest)
    return project_id


def test_vector_store_add_search_ranking_and_filters(pg_pool):
    assert encoder_dimension() == 384
    pid = _create_project()
    vs = VectorStore(pid, partition="prose")

    ids = vs.add(
        [
            "长安古城雪夜追凶，主角林枫拔刀护住玉佩",
            "江南水乡春季茶会，商贾谈笑风生",
            "雪夜长街刀光闪烁，刺客逼近主角林枫",
        ],
        [
            {"chapter_id": "CH_001", "location": "长安", "characters": ["林枫", "刺客"]},
            {"chapter_id": "CH_002", "location": "江南", "characters": ["苏晚"]},
            {"chapter_id": "CH_003", "location": "长安", "characters": ["林枫"]},
        ],
    )
    assert len(ids) == 3
    assert vs.count() == 3

    # Exact/similar query ranks matching documents highest by inner product (<#>).
    hits = vs.search("长安古城雪夜追凶，主角林枫拔刀护住玉佩", top_k=3)
    assert len(hits) == 3
    assert hits[0]["chapter_id"] == "CH_001"
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)

    # Scalar JSONB @> filter.
    changan = vs.search("雪夜", top_k=5, filter_dict={"location": "长安"})
    assert {h["chapter_id"] for h in changan} == {"CH_001", "CH_003"}

    # List filter matches scalar metadata value OR array metadata elements.
    by_loc_list = vs.search("雪夜", top_k=5, filter_dict={"location": ["江南", "洛阳"]})
    assert [h["chapter_id"] for h in by_loc_list] == ["CH_002"]

    by_char_list = vs.search("雪夜", top_k=5, filter_dict={"characters": ["刺客", "不存在"]})
    assert [h["chapter_id"] for h in by_char_list] == ["CH_001"]

    # Empty list filter matches nothing.
    assert vs.search("雪夜", top_k=5, filter_dict={"location": []}) == []


def test_vector_store_delete_and_atomic_rebuild(pg_pool, monkeypatch):
    pid = _create_project("book_p4_del")
    vs = VectorStore(pid, partition="prose")

    ids = vs.add(
        ["第一段内容很长用来测试删除", "第二段内容用来测试条件删除", "第三段内容用来测试按章删除"],
        [
            {"chapter_id": "CH_001", "tag": "keep"},
            {"chapter_id": "CH_002", "tag": "drop"},
            {"chapter_id": "CH_003", "tag": "keep"},
        ],
    )
    assert vs.delete_by_ids([ids[0]]) == 1
    assert vs.count() == 2

    assert vs.delete_where("tag", "drop") == 1
    assert vs.count() == 1

    assert vs.delete_chapter(3) == 1
    assert vs.count() == 0

    vs.add(["保留旧向量A", "保留旧向量B"], [{"chapter_id": "CH_001"}, {"chapter_id": "CH_002"}])
    assert vs.count() == 2

    # Also verify non-finite NaN metadata is rejected by strict JSONB.
    with pytest.raises(ValueError):
        vs.add(["测试"], [{"chapter_id": "CH_004", "bad": float("nan")}])
    assert vs.count() == 2

    # Failed rebuild_from rolls back cleanly so prior vectors survive.
    def _boom_encode(self, texts, normalize_embeddings=True):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr("tests.conftest._FakeSentenceTransformer.encode", _boom_encode)
    with pytest.raises(RuntimeError, match="encoder failed"):
        vs.rebuild_from(["新向量"], [{"chapter_id": "CH_010"}])
    assert vs.count() == 2


def test_vector_store_dimension_mismatch_raises(pg_pool, monkeypatch):
    pid = _create_project("book_p4_dim")
    vs = VectorStore(pid)

    monkeypatch.setattr("ai_novel.memory.embedding._ENCODER_CACHE", None)
    monkeypatch.setattr("tests.conftest._FakeSentenceTransformer._dim", 64)
    with pytest.raises(ValueError, match="dimension mismatch"):
        vs.add(["错误维度文本"], [{"chapter_id": "CH_001"}])
    assert vs.count() == 0


def test_l3_index_keyword_search_and_upsert(pg_pool):
    pid = _create_project("book_p4_kw")
    idx = L3Index(pid)

    idx.add_document("prose_archive", "CH_001", "林枫在长安客栈发现神秘玉佩", {"chapter": 1})
    idx.add_document("prose_archive", "CH_002", "苏晚在江南集市打听消息", {"chapter": 2})
    idx.add_document("dialog_archive", "CH_001", "玉佩不能落入刺客手中", {"chapter": 1})

    hits = idx.search("prose_archive", "玉佩 长安", top_k=2)
    assert len(hits) == 1
    assert hits[0]["doc_id"] == "CH_001"
    assert hits[0]["partition"] == "prose_archive"

    # Upsert replaces content in place for the same (partition, doc_id).
    idx.add_document("prose_archive", "CH_002", "苏晚也在长安找到第二块玉佩", {"chapter": 2})
    hits2 = idx.search("prose_archive", "玉佩 长安", top_k=3)
    assert {h["doc_id"] for h in hits2} == {"CH_001", "CH_002"}

    # VectorStore.count() excludes keyword-only rows with NULL embedding by default.
    vs = VectorStore(pid, partition="prose_archive")
    assert vs.count() == 0
    assert vs.count(vectors_only=False) == 2


def test_l3_builder_and_context_assembly_end_to_end(pg_pool):
    pid = _create_project("book_p4_e2e")
    l2 = L2Store(pid)
    l2.init_defaults(pid)
    l2.write(
        AMSDocument(
            agent_id="world-builder",
            module_name="World_Codex",
            module_type="L2_GLOBAL_STATE",
            updated_by="test",
            payload={"setting": "大唐长安玄幻世界"},
        )
    )

    l1 = L1Buffer(pid)
    l1.append_chapter_summary(
        ChapterSummary(
            chapter_id="CH_001",
            title="雪夜玉佩",
            summary_200="林枫在雪夜长安发现神秘玉佩并击退黑衣刺客。",
            key_events=[
                KeyEvent(
                    event_type="discovery",
                    characters_involved=["林枫", "黑衣刺客"],
                    location="长安",
                    outcome="林枫得到半块古玉",
                )
            ],
        )
    )
    l1.append_prose("CH_001", "雪落长安，石阶寒光。")

    builder = L3Builder(pid)
    prose = "长安城的冬夜格外寒冷，雪片不断落在青石板路上。林枫握紧手中半块残缺的古玉，警惕地望向巷口那道黑影。"
    builder.index_chapter("CH_001", prose)
    initial_count = builder.count()
    assert initial_count == 3  # 1 event + 1 summary + 1 prose chunk

    # Re-indexing same chapter is idempotent.
    builder.index_chapter("CH_001", prose)
    assert builder.count() == initial_count

    xml = assemble_context(
        agent_id="editor",
        l2_store=l2,
        l1_buffer=l1,
        l3_builder=builder,
        task_input={"beat_sheet": {"character_assets_used": ["林枫"], "objective": "玉佩线索"}},
        system_instruction="你是小说编辑",
    )
    assert "<context_assembly>" in xml
    assert "大唐长安玄幻世界" in xml
    assert "雪夜玉佩" in xml
    assert "recent_prose" in xml
    assert "CH_001" in xml

    # Rebuild replaces all chunks cleanly.
    builder.rebuild_all([("CH_002", "江南烟雨蒙蒙，古桥下乌篷船缓缓驶过，船头站着一位白衣少年。")])
    assert builder.count() == 1
    rebuilt_hits = builder.search("江南烟雨", top_k=3)
    assert rebuilt_hits[0]["chapter_id"] == "CH_002"
