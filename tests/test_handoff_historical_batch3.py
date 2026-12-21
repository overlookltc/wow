"""Regression tests for historical review batch 3: low-priority consistency fixes (PG-backed)."""
import numpy as np
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli_wizard import _extract_json
from ai_novel.memory.embedding import _LocalEncoder, _get_local_model
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.selector import L0Selector
from ai_novel.models import ChapterSummary, EnhancedDirection, KeyEvent
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_chapter, create_project


def test_l3_retrieval_filters_disjoint_event_characters_and_keeps_prose(pg_pool):
    create_project("p1")
    summary = ChapterSummary(
        chapter_id="CH_001",
        title="Rain watch",
        summary_200="Lin and Su search for the watch in the rain.",
        key_events=[
            KeyEvent(
                event_type="discovery",
                characters_involved=["Lin"],
                location="Rainy alley",
                outcome="Lin finds the old watch in the rain",
            ),
            KeyEvent(
                event_type="concealment",
                characters_involved=["Su"],
                location="Rainy alley",
                outcome="Su hides the old watch in the rain",
            ),
        ],
    )
    L1Buffer("p1").append_chapter_summary(summary)
    l3 = L3Builder("p1")
    l3.index_chapter(
        "CH_001",
        "A long enough prose passage about Lin and Su walking through the rain with the old watch.",
    )
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    selector = L0Selector(l2, L1Compressor("p1"), l3)

    hits = selector.get_working_set(
        "beta-reader",
        {
            "scene": "rain watch",
            "beat_sheet": {"character_assets_used": ["Lin"]},
        },
    )["l3_injections"]

    event_texts = [h.get("text", "") for h in hits if h.get("partition") == "events"]
    assert any("Lin finds" in text for text in event_texts)
    assert all("Su hides" not in text for text in event_texts)
    assert any(h.get("partition") == "prose" for h in hits)
    assert any(h.get("partition") == "summary" for h in hits)
    assert len(hits) <= 10

    hits_with_dict_assets = selector.get_working_set(
        "beta-reader",
        {
            "scene": "rain watch",
            "beat_sheet": {
                "character_assets_used": [
                    {"char_id": "PROTAG", "name": "Lin"},
                    {"weird": ["旧怀表"]},
                    None,
                ]
            },
        },
    )["l3_injections"]
    event_texts = [h.get("text", "") for h in hits_with_dict_assets if h.get("partition") == "events"]
    assert any("Lin finds" in text for text in event_texts)
    assert all("Su hides" not in text for text in event_texts)


def test_l2_filter_missing_char_id_does_not_raise_and_keeps_node(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    doc = l2.read("Character_Graph")
    doc.payload = {
        "nodes": [
            {"name": "Lin"},
            {"char_id": "CHAR_A", "name": "Su"},
        ],
        "edges": [
            {"from_id": "CHAR_A", "to_id": "missing"},
            {"from_id": "nameless"},
            {},
        ],
    }
    l2.write(doc)

    result = l2.filter("Character_Graph", characters=["Lin"])
    assert result["nodes"] == [{"name": "Lin"}]
    assert result["edges"] == []

    su = l2.filter("Character_Graph", characters=["Su"])
    assert [n["char_id"] for n in su["nodes"]] == ["CHAR_A"]
    assert len(su["edges"]) == 1


def test_enhanced_direction_fields_all_appear_in_proposal(pg_pool):
    responses = [
        '{"genre": "mystery", "sub_genre": "noir", "title_candidates": ["Clockwork Harbor"], "logline": "L", "tropes": []}',
        '{"setting": "Harbor", "factions": [], "eras": []}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 13}], "seeds": []}',
        '{"protagonist": {"name": "Lin"}, "supporting": []}',
    ]

    class ScriptedLLM:
        def invoke(self, _prompt: str) -> str:
            return responses.pop(0) if responses else "{}"

        __call__ = invoke

    direction = EnhancedDirection(
        story_seed="Clockwork harbor mystery",
        genre="悬疑推理",
        sub_genre="本格",
        tone="冷峻",
        pov="第一人称限知",
        structure_mode="单元+主线混合",
        setting_type="架空海港",
        tech_level="蒸汽机械",
        atmosphere="潮湿阴冷",
        location_hints="钟楼与旧码头",
        volume_count=4,
        chapters_per_volume=13,
        ending_type="开放式结局",
        protagonist_concept="失忆钟表匠",
        protagonist_flaw="害怕被抛弃",
        antagonist_concept="港口审判官",
        supporting_count=6,
        core_relationship="亦敌亦友的搭档",
        character_suggestions=[
            {"type": "导师", "why": "传承手艺", "example": "老钟表师阿衡"}
        ],
    )
    orch = NovelOrchestrator(ScriptedLLM())
    _pid, proposal = orch.init_project_with_proposal(direction)
    assert "## Preferences" in proposal
    for value in (
        "第一人称限知",
        "单元+主线混合",
        "架空海港",
        "蒸汽机械",
        "潮湿阴冷",
        "钟楼与旧码头",
        "4",
        "13",
        "开放式结局",
        "害怕被抛弃",
        "6",
        "亦敌亦友的搭档",
        "导师",
        "传承手艺",
        "老钟表师阿衡",
    ):
        assert value in proposal


def test_extract_json_handles_trailing_and_leading_text_and_code_blocks():
    assert _extract_json('{"options": ["A", "B"]}\nNote: done') == {"options": ["A", "B"]}
    assert _extract_json('Note: [x] not json. Result: {"options": ["A"]} trailing') == {
        "options": ["A"]
    }
    assert _extract_json('prefix [x] then [{"type": "mentor"}] suffix') == [
        {"type": "mentor"}
    ]
    assert _extract_json('```json\n[{"type": "mentor", "why": "guides"}]\n```') == [
        {"type": "mentor", "why": "guides"}
    ]
    assert _extract_json("no json here [x]") is None
    assert _extract_json("12345") is None
    assert _extract_json("") is None


def test_fake_embedding_single_string_and_batch_shapes():
    model = _get_local_model()
    single = model.encode("hello")
    assert single.shape == (512,)
    assert np.isclose(np.linalg.norm(single), 1.0)
    batch = model.encode(["hello", "world"])
    assert batch.shape == (2, 512)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0)

    encoder = _LocalEncoder()
    encoded_single = encoder.encode("hello")
    assert encoded_single.shape == (1, 512)
    assert np.isclose(np.linalg.norm(encoded_single[0]), 1.0)
    assert encoder.encode(["hello", "world"]).shape == (2, 512)


def test_chapter_list_returns_exact_seq_rows(pg_pool):
    create_project("novel", progress={"current_chapter": 3})
    create_chapter("novel", seq=1, title="CH_001", content="CH_001")
    create_chapter("novel", seq=3, title="CH_003", content="CH_003")

    client = TestClient(app)
    response = client.get("/api/novels/novel/chapters")
    assert response.status_code == 200
    listed = response.json()["data"]["chapters"]
    assert [(c["chapter_id"], c["seq"]) for c in listed] == [("CH_001", 1), ("CH_003", 3)]
    assert client.get("/api/novels/novel/chapters/2").status_code == 404
    assert client.get("/api/novels/novel/chapters/3").status_code == 200
