"""Stage 8 P2 regressions: scheduler/DB/L2Store gateways, parsing, API boundaries."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_novel.api.routes import choices as choices_routes
from ai_novel.api.server import app
from ai_novel.db.connection import DBManager
from ai_novel.db.schema import init_platform_db, init_project_db
from ai_novel.interact import service as interact_service
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import (
    AMSDocument,
    BeatSheet,
    ChapterSummary,
    CharacterDelta,
    ProjectManifest,
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


def _write_manifest(
    project_dir: Path,
    project_id: str | None = None,
    *,
    status: str = "serializing",
    progress: dict | None = None,
) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    pid = project_id if project_id is not None else project_dir.name
    manifest = ProjectManifest(
        project_id=pid,
        status=status,
        title=f"Title {pid}",
        genre="悬疑",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        progress=progress if progress is not None else {"current_chapter": 0, "total_published_words": 0},
    )
    (project_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return project_dir


def _write_project(workspace: Path, project_id: str = "p1") -> Path:
    project_dir = _write_manifest(workspace / project_id)
    L2Store(project_dir).init_defaults(project_id)
    return project_dir


# ── P2-7: scheduler status uses DBManager + batched counts + L2Store size ───


def test_status_table_batches_vote_queries_over_1000_ids(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(
        workspace / "p1",
        progress={"current_chapter": 5, "total_published_words": 0},
    )
    novel_db = project_dir / "novel.db"
    platform_db = workspace / "platform.db"
    init_project_db(novel_db)
    init_platform_db(platform_db)

    id_count = 1003
    extra_count = 5
    novel_conn = DBManager.get(novel_db)
    novel_conn.executemany(
        "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [(f"c_{i}", "p1", 1, "Q?", "[]") for i in range(id_count)],
    )
    novel_conn.executemany(
        "INSERT INTO character_polls (poll_id, project_id, week_label, question, candidates_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [(f"p_{i}", "p1", "2026-W01", "Q?", "[]") for i in range(id_count)],
    )
    novel_conn.executemany(
        "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [(f"other_c_{i}", "p_other", 1, "Q?", "[]") for i in range(extra_count)],
    )
    novel_conn.commit()

    platform_conn = DBManager.get(platform_db)
    platform_conn.execute(
        "INSERT INTO users (user_id, nickname) VALUES (?, ?)", ("u1", "Reader")
    )
    platform_conn.executemany(
        "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
        [("u1", f"c_{i}", "opt_a", "p1") for i in range(id_count)],
    )
    platform_conn.executemany(
        "INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id) VALUES (?, ?, ?, ?)",
        [("u1", f"p_{i}", "cand", "p1") for i in range(id_count)],
    )
    platform_conn.executemany(
        "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
        [("u1", f"other_c_{i}", "opt_a", "p_other") for i in range(extra_count)],
    )
    platform_conn.commit()

    # Enforce a real SQLite variable ceiling so an unchunked IN (...) fails.
    platform_conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 500)

    table = TimeSlottedScheduler(workspace).get_status_table()
    assert f"{id_count * 2}票" in table
    assert f"{id_count * 2 + extra_count}票" not in table


def test_status_table_skips_symlinked_platform_db(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1")
    init_project_db(project_dir / "novel.db")
    novel_conn = DBManager.get(project_dir / "novel.db")
    novel_conn.execute(
        "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options_json) "
        "VALUES (?, ?, ?, ?, ?)",
        ("c1", "p1", 1, "Q?", "[]"),
    )
    novel_conn.commit()

    outside_platform = tmp_path / "outside_platform.db"
    init_platform_db(outside_platform)
    platform_conn = DBManager.get(outside_platform)
    platform_conn.execute(
        "INSERT INTO users (user_id, nickname) VALUES (?, ?)", ("u1", "Reader")
    )
    platform_conn.execute(
        "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
        ("u1", "c1", "opt_a", "p1"),
    )
    platform_conn.commit()
    (workspace / "platform.db").symlink_to(outside_platform)

    table = TimeSlottedScheduler(workspace).get_status_table()
    assert "Title p1" in table
    assert "1票" not in table


def test_status_table_skips_symlinked_novel_db(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1")

    outside_novel = tmp_path / "outside_novel.db"
    init_project_db(outside_novel)
    novel_conn = DBManager.get(outside_novel)
    novel_conn.execute(
        "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options_json) "
        "VALUES (?, ?, ?, ?, ?)",
        ("c1", "p1", 1, "Q?", "[]"),
    )
    novel_conn.commit()
    (project_dir / "novel.db").symlink_to(outside_novel)

    init_platform_db(workspace / "platform.db")
    platform_conn = DBManager.get(workspace / "platform.db")
    platform_conn.execute(
        "INSERT INTO users (user_id, nickname) VALUES (?, ?)", ("u1", "Reader")
    )
    platform_conn.execute(
        "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
        ("u1", "c1", "opt_a", "p1"),
    )
    platform_conn.commit()

    table = TimeSlottedScheduler(workspace).get_status_table()
    assert "Title p1" in table
    assert "1票" not in table
    assert "0/1" in table


def test_status_table_memory_size_skips_symlinks_without_creating_l2_dir(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1")
    l2_dir = project_dir / "l2_nusg"
    l2_dir.mkdir()
    (l2_dir / "real.json").write_bytes(b"x" * 2048)

    outside_dir = tmp_path / "outside_l2"
    outside_dir.mkdir()
    (outside_dir / "huge.json").write_bytes(b"x" * (1024 * 1024))
    (l2_dir / "link_dir").symlink_to(outside_dir, target_is_directory=True)
    (l2_dir / "link_file.json").symlink_to(outside_dir / "huge.json")

    linked_project = _write_manifest(workspace / "p_linked")
    linked_target = tmp_path / "linked_l2"
    linked_target.mkdir()
    (linked_target / "huge.json").write_bytes(b"x" * (2 * 1024 * 1024))
    (linked_project / "l2_nusg").symlink_to(linked_target, target_is_directory=True)

    untouched_project = _write_manifest(workspace / "p_untouched")

    table = TimeSlottedScheduler(workspace).get_status_table()
    assert "2KB" in table
    assert "1024KB" not in table
    assert "2048KB" not in table
    assert not (untouched_project / "l2_nusg").exists()
    assert L2Store.directory_size_bytes(project_dir) == 2048
    assert L2Store.directory_size_bytes(linked_project) is None
    assert L2Store.directory_size_bytes(untouched_project) is None


# ── P2-8: character poll via L2Store + relationship colon variants ──────────


def test_create_character_poll_uses_l2store_envelope_and_type_guards(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1")
    l2 = L2Store(project_dir)
    l2.write(AMSDocument(
        agent_id="character-psychologist",
        module_name="Psycho_Matrix",
        module_type="L2_GLOBAL_STATE",
        updated_by="init",
        payload={
            "protagonist": {"name": "林舟", "role": "主角"},
            "supporting": [
                "not-a-dict",
                {"name": "苏晚", "role": "配角"},
                {"name": "陈默", "role": "反派"},
                {"name": 123, "role": "bad-name"},
                {"name": "Later", "role": "excluded"},
            ],
        },
    ))
    interact = InteractService(project_dir)
    orch = NovelOrchestrator(workspace, llm=None)

    poll = orch._create_character_poll(project_dir, "p1", "2026-W01", interact)
    assert poll is not None
    assert [c.name for c in poll.candidates] == ["林舟", "苏晚", "陈默"]
    assert [c.role for c in poll.candidates] == ["主角", "配角", "反派"]
    listed = interact.list_character_polls("p1")
    assert len(listed) == 1
    assert [c.name for c in listed[0].candidates] == ["林舟", "苏晚", "陈默"]

    l2.write(AMSDocument(
        agent_id="character-psychologist",
        module_name="Psycho_Matrix",
        module_type="L2_GLOBAL_STATE",
        updated_by="init",
        payload={"protagonist": ["bad"], "supporting": {"bad": "shape"}},
    ))
    assert orch._create_character_poll(project_dir, "p1", "2026-W02", interact) is None
    assert len(interact.list_character_polls("p1")) == 1

    (project_dir / "l2_nusg" / "Psycho_Matrix.json").write_text(
        "{corrupt", encoding="utf-8"
    )
    assert orch._create_character_poll(project_dir, "p1", "2026-W03", interact) is None


def test_commit_chapter_parses_colon_variants_and_skips_empty_parts(tmp_path):
    workspace = tmp_path / "workspace"
    project_dir = _write_project(workspace, "p1")
    orch = NovelOrchestrator(workspace, llm=None)
    summary = ChapterSummary(
        chapter_id="CH_001",
        summary_200="Lin meets several characters.",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Su：rival"),
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Chen:ally"),
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Wei : 敌对"),
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Mia: friend"),
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change=": ignored"),
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Ghost:"),
            ]
        ),
    )
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        orch.final_commit("p1", {
            "chapter_seq": 1,
            "chapter_summary": summary,
            "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="SETUP"),
            "n7_prose": "Lin meets everyone in the hall.",
            "n3_character_audit": {},
        })

    cg = CharacterGraph(L2Store(project_dir).read_payload("Character_Graph"))
    lin = cg.find_node_by_name("Lin")
    assert lin is not None
    for target_name, relation in (
        ("Su", "rival"),
        ("Chen", "ally"),
        ("Wei", "敌对"),
        ("Mia", "friend"),
    ):
        target = cg.find_node_by_name(target_name)
        assert target is not None, target_name
        edge = cg.get_edge_between(lin.char_id, target.char_id)
        assert edge is not None, target_name
        assert edge.relation_type == relation
    assert cg.find_node_by_name("Ghost") is None
    assert all(node.name.strip() for node in cg.nodes)


# ── P2-9: chapter dedupe, manifest loader, exact choice deadline ────────────


def test_chapter_views_dedupe_by_seq_preferring_zero_padded(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    project_dir = _write_manifest(
        workspace / "p1",
        progress={"current_chapter": 2, "total_published_words": 0},
    )
    chapters_dir = project_dir / "chapters"
    chapters_dir.mkdir()
    for name, title, body in (
        ("CH_1.md", "unpadded", "body unpadded"),
        ("CH_001.md", "padded", "body padded"),
        ("CH_2.md", "two", "body two"),
        ("CH_02.md", "zero-two", "body zero-two"),
    ):
        (chapters_dir / name).write_text(
            f"---\ntitle: {title}\n---\n\n{body}", encoding="utf-8"
        )

    client = TestClient(app)
    listed = client.get("/api/novels/p1/chapters").json()["data"]["chapters"]
    assert [c["seq"] for c in listed] == [1, 2]
    assert listed[0]["chapter_id"] == "CH_001"
    assert listed[0]["title"] == "padded"
    assert listed[1]["chapter_id"] == "CH_02"

    one = client.get("/api/novels/p1/chapters/1").json()["data"]
    assert one["chapter_id"] == "CH_001"
    assert one["title"] == "padded"

    two = client.get("/api/novels/p1/chapters/2").json()["data"]
    assert two["chapter_id"] == listed[1]["chapter_id"]
    assert two["title"] == listed[1]["title"]

    latest = client.get("/api/novels/p1/chapters/latest").json()["data"]
    assert latest["seq"] == 2
    assert latest["chapter_id"] == listed[1]["chapter_id"] == two["chapter_id"]


def test_profile_and_stats_use_unified_manifest_loader_and_fail_closed(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    project_dir = _write_manifest(
        workspace / "p1",
        progress={"current_chapter": 3, "total_published_words": 1234},
    )
    client = TestClient(app)

    profile = client.get("/api/novels/p1/profile")
    assert profile.status_code == 200
    assert profile.json()["data"]["total_chapters"] == 3
    assert profile.json()["data"]["total_words"] == 1234
    stats = client.get("/api/novels/p1/stats")
    assert stats.status_code == 200
    assert stats.json()["data"]["total_chapters"] == 3
    assert stats.json()["data"]["total_words"] == 1234

    data = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    data["progress"] = []
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    for route in ("profile", "stats"):
        response = client.get(f"/api/novels/p1/{route}")
        assert response.status_code == 500
        assert response.json()["detail"] == "Invalid project manifest"

    assert client.get("/api/novels/missing/profile").status_code == 404
    assert client.get("/api/novels/missing/stats").status_code == 404


def test_current_choice_and_vote_reject_at_exact_deadline_boundary(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    project_dir = _write_manifest(workspace / "p1")
    instant = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    interact = InteractService(project_dir)
    choice = interact.create_plot_choice(
        "p1",
        1,
        "CH_001",
        "Choose?",
        "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
        deadline=instant,
    )

    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    headers = {"X-User-Token": created["api_token"]}

    class FixedDatetime(datetime):
        current = instant

        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return cls.current.replace(tzinfo=None)
            return cls.current.astimezone(tz)

    monkeypatch.setattr(choices_routes, "datetime", FixedDatetime)
    monkeypatch.setattr(interact_service, "datetime", FixedDatetime)

    current = client.get("/api/novels/p1/choices/current")
    assert current.status_code == 200
    assert current.json()["data"] is None
    rejected = client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": created["user_id"], "option_id": "opt_a"},
        headers=headers,
    )
    assert rejected.status_code == 400
    assert interact.get_plot_choice(choice.choice_id).total_votes == 0

    FixedDatetime.current = instant - timedelta(microseconds=1)
    current = client.get("/api/novels/p1/choices/current")
    assert current.status_code == 200
    assert current.json()["data"]["choice_id"] == choice.choice_id
    accepted = client.post(
        f"/api/choices/{choice.choice_id}/vote",
        json={"user_id": created["user_id"], "option_id": "opt_a"},
        headers=headers,
    )
    assert accepted.status_code == 200
    assert accepted.json()["data"]["total_votes"] == 1
