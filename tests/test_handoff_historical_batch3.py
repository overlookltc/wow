"""Regression tests for historical review batch 3: low-priority consistency fixes."""
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli import main as cli_main
from ai_novel.cli_wizard import _extract_json
from ai_novel.db.connection import DBManager
from ai_novel.db.schema import init_platform_db
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.embedding import _LocalEncoder, _get_local_model
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.selector import L0Selector
from ai_novel.models import (
    ChapterSummary,
    EnhancedDirection,
    KeyEvent,
    ProjectManifest,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.store import UserStore


def _manifest(project_id: str, **overrides) -> ProjectManifest:
    data = dict(
        project_id=project_id,
        status="serializing",
        title="Book",
        genre="g",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 0, "total_published_words": 0},
    )
    data.update(overrides)
    return ProjectManifest(**data)


# ── 1. L3 event retrieval filters events by active characters ───────────────


def test_l3_retrieval_filters_disjoint_event_characters_and_keeps_prose(tmp_path):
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
    L1Buffer(tmp_path).append_chapter_summary(summary)
    l3 = L3Builder(tmp_path)
    l3.index_chapter(
        "CH_001",
        "A long enough prose passage about Lin and Su walking through the rain with the old watch.",
    )
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    selector = L0Selector(l2, L1Compressor(tmp_path), l3)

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

    # Structured/abnormal asset entries still resolve char_id / name tokens without crashing.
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


# ── 2. L2Store.filter tolerates nodes without char_id ───────────────────────


def test_l2_filter_missing_char_id_does_not_raise_and_keeps_node(tmp_path):
    l2 = L2Store(tmp_path)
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


# ── 3. EnhancedDirection fields appear in project_proposal.md ───────────────


def test_enhanced_direction_fields_all_appear_in_proposal(tmp_path):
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
    orch = NovelOrchestrator(tmp_path, ScriptedLLM())
    pid = orch.init_project(direction)
    proposal = (tmp_path / pid / "project_proposal.md").read_text(encoding="utf-8")
    assert "## 创作偏好" in proposal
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


# ── 4. Wizard JSON extraction robustness ────────────────────────────────────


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


# ── 5. Fake embedding single-string shape matches SentenceTransformer ───────


def test_fake_embedding_single_string_and_batch_shapes():
    model = _get_local_model()
    single = model.encode("hello")
    assert single.shape == (64,)
    assert np.isclose(np.linalg.norm(single), 1.0)
    batch = model.encode(["hello", "world"])
    assert batch.shape == (2, 64)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0)

    encoder = _LocalEncoder()
    encoded_single = encoder.encode("hello")
    assert encoded_single.shape == (1, 64)
    assert np.isclose(np.linalg.norm(encoded_single[0]), 1.0)
    assert encoder.encode(["hello", "world"]).shape == (2, 64)


# ── 6. Directory name vs canonical manifest.project_id ──────────────────────


def test_api_rejects_mismatched_manifest_project_id_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    folder = tmp_path / "folder_a"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        _manifest(
            "proj_a",
            title="Book A",
            progress={"current_chapter": 4, "total_published_words": 1234},
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    client = TestClient(app)

    listed = client.get("/api/novels")
    assert listed.status_code == 200
    assert listed.json()["data"]["novels"] == []

    mismatch = client.get("/api/novels/folder_a/profile")
    assert mismatch.status_code == 500
    assert mismatch.json()["detail"] == "Invalid project manifest"
    assert client.get("/api/novels/proj_a/profile").status_code == 404
    stats = client.get("/api/novels/folder_a/stats")
    assert stats.status_code == 500
    assert stats.json()["detail"] == "Invalid project manifest"

    # No ghost project/DB is created for the mismatched directory or alias id.
    assert not (folder / "novel.db").exists()
    assert not (tmp_path / "proj_a").exists()
    assert not (tmp_path / "platform.db").exists()



def test_cli_interact_rejects_mismatched_manifest_project_id(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    folder = workspace / "folder_a"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(
        _manifest(
            "proj_a",
            title="Book A",
            progress={"current_chapter": 3, "total_published_words": 100},
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")

    for argv in (
        ["ai-novel", "interact", "choices", "folder_a"],
        ["ai-novel", "interact", "choices", "proj_a"],
        ["ai-novel", "interact", "polls", "folder_a"],
        ["ai-novel", "interact", "heat", "folder_a"],
        ["ai-novel", "interact", "poll", "create", "folder_a"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exited:
            cli_main()
        assert exited.value.code == 1
        captured = capsys.readouterr()
        assert "Error" in (captured.out + captured.err)
        assert not (folder / "novel.db").exists()
        assert not (workspace / "platform.db").exists()


def test_resolve_plot_choice_fails_closed_for_mismatched_dir(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    folder = workspace / "folder_a"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        _manifest(
            "proj_a",
            progress={"current_chapter": 10, "total_published_words": 5000},
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    db = workspace / "platform.db"
    init_platform_db(db)
    conn = sqlite3.connect(db)
    for i in range(11):
        uid = f"reader_{i}"
        conn.execute(
            "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) "
            "VALUES (?, ?, ?, 't', 't')",
            (uid, uid, uid),
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (?, ?, ?)",
            (uid, "proj_a", 10),
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
            (uid, "choice_a", "opt_a", "proj_a"),
        )
    conn.commit()
    conn.close()
    DBManager.close_all()

    orch = NovelOrchestrator(workspace, llm=None)
    for project_ref in ("folder_a", "proj_a"):
        effective, winner = orch._resolve_plot_choice(
            SimpleNamespace(choice_id="choice_a", project_id=project_ref)
        )
        assert (effective, winner) == (False, None)

    effective, winner = orch._resolve_plot_choice(
        SimpleNamespace(choice_id="choice_a", project_id="missing_proj")
    )
    assert (effective, winner) == (False, None)


# ── 7. Chapter fallback numbering does not collide with numeric chapters ────


def test_chapter_list_ignores_non_numeric_files(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    project = tmp_path / "novel"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps({"project_id": "novel", "progress": {"current_chapter": 3}}),
        encoding="utf-8",
    )
    chapters = project / "chapters"
    chapters.mkdir()
    for stem in ("CH_001", "CH_003", "CH_extra_a", "CH_extra_b"):
        (chapters / f"{stem}.md").write_text(
            f"---\ntitle: {stem}\n---\n{stem}\n", encoding="utf-8"
        )

    client = TestClient(app)
    response = client.get("/api/novels/novel/chapters")
    assert response.status_code == 200
    listed = response.json()["data"]["chapters"]
    assert [(c["chapter_id"], c["seq"]) for c in listed] == [("CH_001", 1), ("CH_003", 3)]
    assert client.get("/api/novels/novel/chapters/2").status_code == 404
    assert client.get("/api/novels/novel/chapters/3").status_code == 200
