"""Non-gate node fallbacks are logged + recorded; core init steps fail loudly."""
import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n3_character, make_n4_narrative, make_n5_plot, make_n6_dialog, make_n10_cover
from ai_novel.db.chapter_repo import ChapterRepository, export_project_chapters
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.init_phase import InitPhaseError
from tests._pg_helpers import create_project


class ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def __call__(self, prompt):
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


def stores():
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    return l2, L1Buffer("p1"), L3Builder("p1")


@pytest.mark.parametrize("factory,node,out_key", [
    (make_n4_narrative, "N4", "n4_narrative_decision"),
    (make_n3_character, "N3", "n3_character_audit"),
    (make_n6_dialog, "N6", "n6_dialog_scene"),
    (make_n10_cover, "N10", "n10_cover_output"),
])
def test_unparseable_node_output_is_logged_and_recorded(pg_pool, caplog, factory, node, out_key):
    fn = factory(ScriptedLLM(["抱歉，我无法输出 JSON"]), *stores())
    with caplog.at_level(logging.WARNING):
        out = fn(ChapterState(project_id="p1", chapter_seq=7))
    assert out[out_key]  # defaults filled in
    assert out["fallbacks"] == {node: "unparseable output"}
    assert any(f"{node} output unparseable for chapter 7" in r.getMessage() for r in caplog.records)


def test_valid_node_output_records_no_fallback(pg_pool):
    fn = make_n3_character(ScriptedLLM(['{"consistency_score": 9}']), *stores())
    out = fn(ChapterState(project_id="p1", chapter_seq=1, fallbacks={"N3": "unparseable output", "N4": "x"}))
    assert out["fallbacks"] == {"N4": "x"}  # N3 cleared, others kept


def test_n5_template_regurgitation_is_recorded(pg_pool):
    with patch.object(BeatSheet, "is_template_regurgitation", return_value=True):
        out = make_n5_plot(ScriptedLLM(['{"chapter_id": "CH_001"}']), *stores())(
            ChapterState(project_id="p1", chapter_seq=1))
    assert out["fallbacks"] == {"N5": "template regurgitation"}


def test_fallback_cleared_when_node_recovers_in_revise_loop(pg_pool):
    n5 = '{"chapter_id": "CH_001", "structural_role": "setup"}'
    llm = ScriptedLLM([
        '{"branch_type": "conservative"}', n5, "not json", '{"scenes": []}', "draft 1",
        '{"verdict": "Revise", "revision_notes": "fix"}',
        n5, '{"consistency_score": 9}', '{"scenes": []}', "draft 2",
        '{"verdict": "Pass"}', '{"overall_verdict": "Pass"}', '{"cover_image_prompt": "c"}',
    ])
    graph = build_chapter_factory(llm, *stores())
    result = graph.invoke(ChapterState(project_id="p1", chapter_seq=1), config={"configurable": {"thread_id": "t"}})
    assert result["n7_prose"] == "draft 2"
    assert result["fallbacks"] == {}


# ── commit records fallbacks ───────────────────────────────────────────────

INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


@pytest.fixture
def project(pg_pool):
    orch = NovelOrchestrator(ScriptedLLM(INIT))
    pid = orch.init_project("fallback novel")
    orch.confirm_project(pid)
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        yield orch, pid


def _result(**extra):
    r = {
        "chapter_seq": 1,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "正文。",
    }
    r.update(extra)
    return r


def test_commit_writes_fallbacks_to_frontmatter(project, caplog, tmp_path):
    orch, pid = project
    with caplog.at_level(logging.WARNING):
        orch.final_commit(pid, _result(fallbacks={"N6": "unparseable output", "N3": "unparseable output"}))
    record = ChapterRepository().get(pid, 1)
    assert record is not None and record.fallbacks == ["N3", "N6"]
    exported = export_project_chapters(pid, tmp_path / "out")
    text = (exported[0]).read_text(encoding="utf-8")
    assert "fallbacks: N3, N6\n" in text.split("---")[1]
    assert any("committed with node fallbacks" in r.getMessage() for r in caplog.records)

    # Not exposed to readers through the API
    from ai_novel.api.server import app
    data = TestClient(app).get(f"/api/novels/{pid}/chapters/1").json()["data"]
    assert "fallbacks" not in data and "fallbacks" not in data["body"]


def test_commit_without_fallbacks_has_no_line(project, tmp_path):
    orch, pid = project
    orch.final_commit(pid, _result())
    record = ChapterRepository().get(pid, 1)
    assert record is not None and record.fallbacks == []
    exported = export_project_chapters(pid, tmp_path / "out")
    assert "fallbacks:" not in exported[0].read_text(encoding="utf-8")


# ── init fails loudly ──────────────────────────────────────────────────────

@pytest.mark.parametrize("bad_step,step_name", [
    (0, "genre-specialist"), (1, "world-builder"),
    (2, "narrative-designer-init"), (3, "character-psychologist-init"),
])
def test_init_aborts_and_cleans_up_on_unparseable_core_step(pg_pool, bad_step, step_name):
    responses = list(INIT)
    responses[bad_step] = "I cannot comply."
    orch = NovelOrchestrator(ScriptedLLM(responses))
    with pytest.raises(InitPhaseError, match=step_name):
        orch.init_project("doomed novel")
    assert ProjectRepository().get("doomed_novel") is None


def test_init_failure_keeps_preexisting_project(pg_pool):
    from ai_novel.orchestrator.init_phase import ProjectAlreadyExists

    create_project("existing", title="Keep Me")
    orch = NovelOrchestrator(ScriptedLLM(["nope"]))
    with pytest.raises(ProjectAlreadyExists):
        orch.init_project("existing")
    kept = ProjectRepository().get("existing")
    assert kept is not None and kept.title == "Keep Me"


def test_init_without_api_key_leaves_no_project(pg_pool):
    from ai_novel.cli import LLMNotConfiguredError, MissingLLM
    orch = NovelOrchestrator(MissingLLM())
    with pytest.raises(LLMNotConfiguredError):
        orch.init_project("keyless novel")
    assert ProjectRepository().get("keyless_novel") is None


def test_cli_init_with_unusable_output_exits_1(pg_pool, monkeypatch, capsys):
    from ai_novel import cli
    monkeypatch.setattr(cli, "_build_llm", lambda: ScriptedLLM(["not json"]))
    monkeypatch.setattr("sys.argv", ["ai-novel", "init", "cli novel"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "genre-specialist" in capsys.readouterr().err
