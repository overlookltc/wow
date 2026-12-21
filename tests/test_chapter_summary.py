import json

from ai_novel.models import ChapterSummary, StateChanges, KeyEvent, CharacterDelta, LocationDelta, SeedDelta
from ai_novel.memory.l1_buffer import L1Buffer


class TestChapterSummary:
    def test_minimal_summary(self):
        cs = ChapterSummary(
            chapter_id="CH_001",
            title="开幕",
            summary_200="故事开始。",
            key_events=[],
            state_changes=StateChanges(),
            unresolved_threads=[],
            new_elements=["主角登场"],
        )
        d = cs.model_dump()
        assert d["chapter_id"] == "CH_001"
        assert d["summary_200"] == "故事开始。"

    def test_full_summary(self):
        cs = ChapterSummary(
            chapter_id="CH_042",
            title="迷雾中的背叛",
            summary_200="主角发现ALLY_X通敌。",
            key_events=[
                KeyEvent(
                    event_type="betrayal_reveal",
                    characters_involved=["PROTAG", "ALLY_X"],
                    location="长安-丞相府",
                    trigger_seed="SED_007",
                    outcome="PROTAG与ALLY_X关系破裂",
                )
            ],
            state_changes=StateChanges(
                character_deltas=[
                    CharacterDelta(
                        id="PROTAG",
                        stress_level="5→8",
                        location_change="洛阳→长安",
                        relationship_change="ALLY_X: ally→rival",
                    )
                ],
                location_deltas=[
                    LocationDelta(id="长安", status="城门被毁")
                ],
                seed_deltas=[
                    SeedDelta(id="SED_007", old_status="planted", new_status="advanced")
                ],
            ),
            unresolved_threads=["SED_003 已15章未提及"],
            new_elements=["FACTION_D使者登场"],
        )
        d = cs.model_dump()
        assert len(d["key_events"]) == 1
        assert d["key_events"][0]["event_type"] == "betrayal_reveal"
        assert len(d["state_changes"]["character_deltas"]) == 1
        assert d["state_changes"]["character_deltas"][0]["relationship_change"] == "ALLY_X: ally→rival"

    def test_json_roundtrip(self):
        cs = ChapterSummary(
            chapter_id="CH_001",
            title="测试",
            summary_200="这是测试。",
        )
        s = json.dumps(cs.model_dump(), ensure_ascii=False)
        cs2 = ChapterSummary(**json.loads(s))
        assert cs2.chapter_id == "CH_001"
        assert cs2.summary_200 == "这是测试。"


class TestL1BufferSummaries:
    def test_append_and_retrieve(self, pg_pool):
        from tests._pg_helpers import create_project

        create_project("p_sum")
        buf = L1Buffer("p_sum")
        cs = ChapterSummary(chapter_id="CH_001", title="测试", summary_200="摘要1")
        buf.append_chapter_summary(cs)

        all_s = buf.get_chapter_summaries()
        assert len(all_s) == 1
        assert all_s[0]["chapter_id"] == "CH_001"

    def test_range_filter(self, pg_pool):
        from tests._pg_helpers import create_project

        create_project("p_sum")
        buf = L1Buffer("p_sum")
        for i in range(1, 6):
            buf.append_chapter_summary(
                ChapterSummary(chapter_id=f"CH_{i:03d}", title=f"第{i}章", summary_200=f"摘要{i}")
            )

        subset = buf.get_chapter_summaries(chapter_range=(2, 4))
        assert len(subset) == 3
        ids = {s["chapter_id"] for s in subset}
        assert ids == {"CH_002", "CH_003", "CH_004"}
