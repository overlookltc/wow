"""Stage 8 P2 regressions (PG-backed): scheduler aggregation, L2Store, relationship colons, exact deadline."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_novel.api.routes import choices as choices_routes
from ai_novel.api.server import app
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
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_chapter, create_project


def test_status_table_aggregates_votes_and_memory_size_in_pg(pg_pool):
    create_project("p1", status="serializing", title="Title p1", progress={"current_chapter": 5})
    create_project("p_other", status="serializing", title="Other")
    with pg_pool.transaction() as conn:
        conn.execute("INSERT INTO users (user_id, nickname, api_token) VALUES ('u1', 'Reader', 'tok_u1')")
        conn.execute(
            "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options, status, deadline) "
            "VALUES ('c1', 'p1', 1, 'Q?', '[]'::jsonb, 'active', NOW() + INTERVAL '1 day'), "
            "('c_other', 'p_other', 1, 'Q?', '[]'::jsonb, 'active', NOW() + INTERVAL '1 day')"
        )
        conn.execute(
            "INSERT INTO character_polls (poll_id, project_id, week_label, question, candidates, status) "
            "VALUES ('pl1', 'p1', '2026-W01', 'Q?', '[]'::jsonb, 'active')"
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) "
            "VALUES ('u1', 'c1', 'opt_a', 'p1'), ('u1', 'c_other', 'opt_a', 'p_other')"
        )
        conn.execute(
            "INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id) "
            "VALUES ('u1', 'pl1', 'cand', 'p1')"
        )
    import hashlib
    incompressible = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(128))
    L2Store("p1").write(AMSDocument(
        agent_id="world-builder",
        module_name="World_Codex",
        module_type="L2_GLOBAL_STATE",
        updated_by="test",
        payload={"blob": incompressible},
    ))

    table = TimeSlottedScheduler().get_status_table()
    assert "2 votes" in table
    assert "3 votes" not in table
    assert L2Store.directory_size_bytes("p1") >= 2048


def test_create_character_poll_uses_l2store_envelope_and_type_guards(pg_pool):
    create_project("p1")
    l2 = L2Store("p1")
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
    interact = InteractService()
    orch = NovelOrchestrator(llm=None)

    poll = orch._create_character_poll("p1", "2026-W01", interact)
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
    assert orch._create_character_poll("p1", "2026-W02", interact) is None
    assert len(interact.list_character_polls("p1")) == 1

    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE l2_documents SET payload = '\"corrupt\"'::jsonb "
            "WHERE project_id = 'p1' AND module_name = 'Psycho_Matrix'"
        )
    assert orch._create_character_poll("p1", "2026-W03", interact) is None


def test_commit_chapter_parses_colon_variants_and_skips_empty_parts(pg_pool):
    create_project("p1")
    L2Store("p1").init_defaults("p1")
    orch = NovelOrchestrator(llm=None)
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

    cg = CharacterGraph(L2Store("p1").read_payload("Character_Graph"))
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


def test_chapter_views_order_by_seq_and_profile_stats_match(pg_pool):
    create_project("p1", progress={"current_chapter": 2, "total_published_words": 1234})
    create_chapter("p1", seq=1, title="padded", content="body padded")
    create_chapter("p1", seq=2, title="zero-two", content="body zero-two")

    client = TestClient(app)
    listed = client.get("/api/novels/p1/chapters").json()["data"]["chapters"]
    assert [c["seq"] for c in listed] == [1, 2]
    assert listed[0]["chapter_id"] == "CH_001"
    assert listed[1]["chapter_id"] == "CH_002"

    assert client.get("/api/novels/p1/profile").json()["data"]["total_chapters"] == 2
    assert client.get("/api/novels/p1/stats").json()["data"]["total_words"] == 1234
    assert client.get("/api/novels/missing/profile").status_code == 404
    assert client.get("/api/novels/missing/stats").status_code == 404


def test_current_choice_and_vote_reject_at_exact_deadline_boundary(pg_pool, monkeypatch):
    create_project("p1")
    instant = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    interact = InteractService()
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
