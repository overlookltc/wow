"""Regression tests for historical review batch 3: low-priority consistency fixes."""
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


def test_api_uses_canonical_manifest_project_id_for_mismatched_dir(tmp_path, monkeypatch):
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
    svc = InteractService(folder)
    choice = svc.create_plot_choice(
        "proj_a",
        4,
        "CH_004",
        "Where next?",
        "",
        [
            PlotOption(option_id="opt_a", label="A", title="Option A", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="Option B", description="", hint=""),
        ],
    )
    poll_closed = svc.create_character_poll(
        "proj_a",
        "2026-W01",
        "Who first?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )
    poll_active = svc.create_character_poll(
        "proj_a",
        "2026-W02",
        "Who second?",
        [CharacterCandidate(candidate_id="c2", name="Su", role="配角", quote="")],
    )

    from tests.conftest import register_users

    register_users(tmp_path, "u1")
    token = UserStore(tmp_path).get_user("u1").api_token
    headers = {"X-User-Token": token}
    client = TestClient(app)

    current_choice = client.get("/api/novels/folder_a/choices/current")
    assert current_choice.status_code == 200
    assert current_choice.json()["data"]["choice_id"] == choice.choice_id
    assert client.get("/api/novels/proj_a/choices/current").json()["data"]["choice_id"] == choice.choice_id

    current_poll = client.get("/api/novels/folder_a/polls/current")
    assert current_poll.status_code == 200
    assert current_poll.json()["data"]["poll_id"] == poll_active.poll_id

    recent = client.get("/api/novels/folder_a/polls/recent")
    assert recent.status_code == 200
    assert [p["poll_id"] for p in recent.json()["data"]] == [poll_closed.poll_id]

    heat = client.get("/api/novels/folder_a/heat-ranking")
    assert heat.status_code == 200
    assert {item["candidate_id"] for item in heat.json()["data"]["ranking"]} == {"c1", "c2"}

    # Voting through the index (choice.project_id == proj_a) resolves folder_a.
    vote_choice_resp = client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": "u1", "option_id": "opt_a"},
        headers=headers,
    )
    assert vote_choice_resp.status_code == 200, vote_choice_resp.text
    assert vote_choice_resp.json()["data"]["total_votes"] == 1
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1

    vote_poll_resp = client.post(
        f"/api/polls/{poll_active.poll_id}/vote",
        json={"user_id": "u1", "candidate_id": "c2"},
        headers=headers,
    )
    assert vote_poll_resp.status_code == 200, vote_poll_resp.text
    assert vote_poll_resp.json()["data"]["total_votes"] == 1
    assert svc.get_character_poll(poll_active.poll_id).total_votes == 1

    # Progress cap comes from folder_a's manifest, while the stored id is proj_a.
    too_far = client.post(
        "/api/users/u1/progress",
        json={"project_id": "folder_a", "chapter_seq": 5, "percent": 50},
        headers=headers,
    )
    assert too_far.status_code == 400
    too_far_canonical = client.post(
        "/api/users/u1/progress",
        json={"project_id": "proj_a", "chapter_seq": 5, "percent": 50},
        headers=headers,
    )
    assert too_far_canonical.status_code == 400
    progress_ok = client.post(
        "/api/users/u1/progress",
        json={"project_id": "folder_a", "chapter_seq": 4, "percent": 50},
        headers=headers,
    )
    assert progress_ok.status_code == 200
    conn = DBManager.get(tmp_path / "platform.db")
    stored = conn.execute(
        "SELECT project_id FROM reading_progress WHERE user_id = 'u1'"
    ).fetchall()
    assert [row[0] for row in stored] == ["proj_a"]
    assert (
        client.get("/api/users/u1/progress/folder_a", headers=headers).json()["data"][
            "current_chapter_seq"
        ]
        == 4
    )
    assert (
        client.get("/api/users/u1/progress/proj_a", headers=headers).json()["data"][
            "current_chapter_seq"
        ]
        == 4
    )

    stats = client.get("/api/novels/folder_a/stats")
    assert stats.status_code == 200
    data = stats.json()["data"]
    assert data["total_chapters"] == 4
    assert data["total_words"] == 1234
    assert data["total_readers"] == 1
    assert data["total_interactions"] == 3
    assert data["total_votes"] == 2



def test_cli_interact_uses_canonical_project_id_for_queries_and_poll_create(
    tmp_path, monkeypatch, capsys
):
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
    l2_dir = folder / "l2_nusg"
    l2_dir.mkdir()
    (l2_dir / "Psycho_Matrix.json").write_text(
        json.dumps({"payload": {"protagonist": {"name": "Lin", "role": "主角"}, "supporting": []}}),
        encoding="utf-8",
    )
    svc = InteractService(folder)
    choice = svc.create_plot_choice(
        "proj_a",
        1,
        "CH_001",
        "Q?",
        "",
        [PlotOption(option_id="a", label="A", title="A", description="", hint="")],
    )
    poll = svc.create_character_poll(
        "proj_a",
        "2026-W01",
        "Q?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )

    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")

    def run(argv):
        monkeypatch.setattr(sys, "argv", argv)
        cli_main()
        return capsys.readouterr().out

    choices_out = run(["ai-novel", "interact", "choices", "folder_a"])
    assert [c["choice_id"] for c in json.loads(choices_out)] == [choice.choice_id]
    choices_out_canonical = run(["ai-novel", "interact", "choices", "proj_a"])
    assert [c["choice_id"] for c in json.loads(choices_out_canonical)] == [choice.choice_id]

    polls_out = run(["ai-novel", "interact", "polls", "folder_a"])
    assert [p["poll_id"] for p in json.loads(polls_out)] == [poll.poll_id]

    heat_out = run(["ai-novel", "interact", "heat", "folder_a"])
    assert {"candidate_id": "c1", "heat": 0} in json.loads(heat_out)["ranking"]

    create_out = run(["ai-novel", "interact", "poll", "create", "folder_a"])
    assert "Character poll created for: proj_a" in create_out
    polls = svc.list_character_polls("proj_a")
    assert len(polls) == 2
    assert all(p.project_id == "proj_a" for p in polls)


def test_resolve_plot_choice_reads_mismatched_dir_manifest_progress(tmp_path):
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
        assert (effective, winner) == (True, "opt_a")

    effective, winner = orch._resolve_plot_choice(
        SimpleNamespace(choice_id="choice_a", project_id="missing_proj")
    )
    assert (effective, winner) == (False, None)


# ── 7. Chapter fallback numbering does not collide with numeric chapters ────


def test_chapter_fallback_numbering_is_unique_and_after_max_numeric_seq(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    project = tmp_path / "novel"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps({"project_id": "novel"}), encoding="utf-8"
    )
    chapters = project / "chapters"
    chapters.mkdir()
    for stem in ("CH_001", "CH_003", "CH_extra_a", "CH_extra_b"):
        (chapters / f"{stem}.md").write_text(
            f"---\ntitle: {stem}\n---\n{stem}\n", encoding="utf-8"
        )

    response = TestClient(app).get("/api/novels/novel/chapters")
    assert response.status_code == 200
    listed = response.json()["data"]["chapters"]
    by_id = {c["chapter_id"]: c["seq"] for c in listed}
    assert by_id["CH_001"] == 1
    assert by_id["CH_003"] == 3
    assert by_id["CH_extra_a"] == 4
    assert by_id["CH_extra_b"] == 5
    assert len({c["seq"] for c in listed}) == len(listed)
    assert [c["chapter_id"] for c in listed][:2] == ["CH_001", "CH_003"]
