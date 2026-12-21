"""Legacy seeds_to_plant ids continue past the highest SED_ number."""
from unittest.mock import patch

from ai_novel.memory.l2_store import L2Store
from ai_novel.models import BeatSheet, ChapterSummary, KeyEvent, Seed
from ai_novel.orchestrator.app import NovelOrchestrator


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def __call__(self, prompt):
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": ["S1"]}',
    '{"protagonist": {"name": "P"}, "supporting": [{"name": "Q"}]}',
]


def test_legacy_seeds_to_plant_continue_past_highest_id(tmp_path):
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(INIT))
    pid = orch.init_project("seed ids")
    orch.confirm_project(pid)
    store = L2Store(tmp_path / pid)
    doc = store.read("Story_Graph")
    doc.payload["seed_pool"]["seeds"] = [
        Seed(seed_id="SED_010", title="high").model_dump(),
        Seed(seed_id="SED_002", title="low").model_dump(),
        Seed(seed_id="NOTE", title="unnumbered").model_dump(),
    ]
    store.write(doc)

    result = {
        "chapter_seq": 1,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "正文内容。",
        "chapter_summary": ChapterSummary(
            chapter_id="CH_001",
            summary_200="摘要",
            key_events=[KeyEvent(event_type="battle", outcome="win")],
        ),
        "n4_narrative_decision": {"seeds_to_plant": ["alpha", "beta"]},
    }
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter", lambda *args, **kwargs: None):
        orch.final_commit(pid, result)

    planted = {
        seed["title"]: seed["seed_id"]
        for seed in store.read("Story_Graph").payload["seed_pool"]["seeds"]
    }
    assert planted["high"] == "SED_010"
    assert planted["low"] == "SED_002"
    assert planted["unnumbered"] == "NOTE"
    assert planted["alpha"] == "SED_011"
    assert planted["beta"] == "SED_012"
