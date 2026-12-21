"""A null or an odd value in one field must not discard a chapter that passed its review."""
from __future__ import annotations

import json

import pytest

from ai_novel.agents.nodes import _chapter_id
from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.timeline_engine import TimelineEngine
from tests.test_chapter_retry import N3, N4, N5, N6, N8_PASS, N9_PASS, N10, RecordingLLM, new_project
from tests.test_english_prompt_pipeline import _tasks


def _write(orch, pid: str, seq: int = 1, **fields) -> RecordingLLM:
    n4 = json.dumps({**json.loads(N4), **fields.pop("n4", {})})
    n3 = json.dumps({**json.loads(N3), **fields.pop("n3", {})})
    orch.llm = llm = RecordingLLM([n4, N5, n3, N6, "prose", N8_PASS, N9_PASS, N10])
    orch.final_commit(pid, orch.run_chapter_for_project(pid, seq))
    assert ChapterRepository().get(pid, seq) is not None
    return llm


def _seeds(pid: str) -> list[dict]:
    return L2Store(pid).read_payload("Story_Graph")["seed_pool"]["seeds"]


@pytest.mark.parametrize(
    "operation",
    [
        {"seed_id": None, "new_status": "advanced"},
        {"seed_id": "SED_001", "new_status": None},
        {"seed_id": 1, "new_status": ["advanced"]},
        {"seed_id": {"id": "SED_001"}, "new_status": "advanced"},
    ],
)
def test_seed_operation_without_a_usable_id_or_status_is_skipped(pg_pool, operation):
    orch, pid = new_project()
    _write(orch, pid, n4={"seeds_to_plant": ["a torn map"], "seed_operations": [operation]})
    assert [seed["title"] for seed in _seeds(pid)] == ["a torn map"]


@pytest.mark.parametrize("role", [None, "", 3, ["cameo"]])
def test_new_character_without_a_usable_role_is_a_cameo(pg_pool, role):
    orch, pid = new_project()
    _write(orch, pid, n3={"new_characters_detected": [{"name": "Mae", "role": role, "relationship_to_protagonist": None}]})
    graph = json.dumps(L2Store(pid).read_payload("Character_Graph"))
    assert "Mae" in graph and "cameo" in graph and "None" not in graph


def test_flashback_with_empty_fields_is_recorded(pg_pool):
    orch, pid = new_project()
    flashback = {"enabled": True, "story_time": None, "pov_character": None, "trigger": None, "flashback_type": None, "key_revelation": None}
    _write(orch, pid, n4={"flashback_annotation": flashback})


def test_copied_placeholders_are_not_planted(pg_pool):
    orch, pid = new_project()
    _write(orch, pid, n4={"seeds_to_plant": ["<seed>", "a torn map"]}, n3={"new_characters_detected": [{"name": "<name>", "role": "cameo"}]})
    assert [seed["title"] for seed in _seeds(pid)] == ["a torn map"]
    assert "<name>" not in json.dumps(L2Store(pid).read_payload("Character_Graph"))


@pytest.mark.parametrize("named_by", ["seed_id", "title", "content"])
def test_seed_is_resolved_by_id_title_or_content(pg_pool, named_by):
    orch, pid = new_project()
    _write(orch, pid, n4={"seeds_to_plant": ["a torn map"]})
    store = L2Store(pid)
    doc = store.read("Story_Graph")
    [seed] = doc.payload["seed_pool"]["seeds"]
    seed["content"] = "Half of it is missing."
    store.write(doc)
    _write(orch, pid, 2, n4={"seeds_to_resolve": [seed[named_by]]})
    assert _seeds(pid)[0]["status"] == "resolved"


# ── flashbacks ────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("CH_001", "CH_001"), ("Chapter 1", "CH_001"), ("ch 12", "CH_012"), (3, "CH_003"), ("3", "CH_003"),
        ("", ""), ("N/A", ""), ("none", ""), (None, ""), (True, ""), (["CH_001"], ""), ("before the book begins", ""),
    ],
)
def test_flashback_chapter_is_read_in_any_spelling(value, expected):
    assert _chapter_id(value) == expected


@pytest.mark.parametrize("target", ["CH_001", "Chapter 1", 1])
def test_flashback_shows_the_state_of_the_chapter_it_returns_to(pg_pool, monkeypatch, target):
    orch, pid = new_project()
    _write(orch, pid)
    monkeypatch.setattr(TimelineEngine, "get_snapshot", lambda self, chapter: {"at": chapter})
    llm = _write(orch, pid, 2, n4={"flashback_annotation": {"enabled": True, "target_chapter": target}})
    assert _tasks(llm, "Agent 3")[0]["snapshot_data"] == {"at": "CH_001"}


def test_flashback_without_a_chapter_does_not_stop_the_run(pg_pool):
    orch, pid = new_project()
    llm = _write(orch, pid, n4={"flashback_annotation": {"enabled": True, "target_chapter": "N/A"}})
    assert "snapshot_data" not in _tasks(llm, "Agent 3")[0]
