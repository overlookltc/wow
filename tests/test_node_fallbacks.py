"""Non-gate node fallbacks are logged + recorded; core init steps fail loudly."""
import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n3_character, make_n4_narrative, make_n5_plot, make_n6_dialog, make_n10_cover
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.init_phase import InitPhaseError


class ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def __call__(self, prompt):
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


def stores(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    return l2, L1Buffer(tmp_path), L3Builder(tmp_path)


@pytest.mark.parametrize("factory,node,out_key", [
    (make_n4_narrative, "N4", "n4_narrative_decision"),
    (make_n3_character, "N3", "n3_character_audit"),
    (make_n6_dialog, "N6", "n6_dialog_scene"),
    (make_n10_cover, "N10", "n10_cover_output"),
])
def test_unparseable_node_output_is_logged_and_recorded(tmp_path, caplog, factory, node, out_key):
    fn = factory(ScriptedLLM(["抱歉，我无法输出 JSON"]), *stores(tmp_path))
    with caplog.at_level(logging.WARNING):
        out = fn(ChapterState(project_id="p1", chapter_seq=7))
    assert out[out_key]  # defaults filled in
    assert out["fallbacks"] == {node: "unparseable output"}
    assert any(f"{node} output unparseable for chapter 7" in r.getMessage() for r in caplog.records)


def test_valid_node_output_records_no_fallback(tmp_path):
    fn = make_n3_character(ScriptedLLM(['{"consistency_score": 9}']), *stores(tmp_path))
    out = fn(ChapterState(project_id="p1", chapter_seq=1, fallbacks={"N3": "unparseable output", "N4": "x"}))
    assert out["fallbacks"] == {"N4": "x"}  # N3 cleared, others kept


def test_n5_template_regurgitation_is_recorded(tmp_path):
    with patch.object(BeatSheet, "is_template_regurgitation", return_value=True):
        out = make_n5_plot(ScriptedLLM(['{"chapter_id": "CH_001"}']), *stores(tmp_path))(
            ChapterState(project_id="p1", chapter_seq=1))
    assert out["fallbacks"] == {"N5": "template regurgitation"}


def test_fallback_cleared_when_node_recovers_in_revise_loop(tmp_path):
    n5 = '{"chapter_id": "CH_001", "structural_role": "setup"}'
    llm = ScriptedLLM([
        '{"branch_type": "conservative"}', n5, "not json", '{"scenes": []}', "draft 1",
        '{"verdict": "Revise", "revision_notes": "fix"}',
        n5, '{"consistency_score": 9}', '{"scenes": []}', "draft 2",
        '{"verdict": "Pass"}', '{"overall_verdict": "Pass"}', '{"cover_image_prompt": "c"}',
    ])
    graph = build_chapter_factory(llm, *stores(tmp_path))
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
def project(tmp_path):
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(INIT))
    pid = orch.init_project("fallback novel")
    orch.confirm_project(pid)
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        yield orch, pid, tmp_path / pid


def _result(**extra):
    r = {
        "chapter_seq": 1,
        "n5_beat_sheet": BeatSheet(chapter_id="CH_001", structural_role="setup"),
        "n7_prose": "正文。",
    }
    r.update(extra)
    return r


def test_commit_writes_fallbacks_to_frontmatter(project, caplog, monkeypatch):
    orch, pid, pdir = project
    with caplog.at_level(logging.WARNING):
        orch.final_commit(pid, _result(fallbacks={"N6": "unparseable output", "N3": "unparseable output"}))
    text = (pdir / "chapters" / "CH_001.md").read_text(encoding="utf-8")
    assert "fallbacks: N3, N6\n" in text.split("---")[1]
    assert any("committed with node fallbacks" in r.getMessage() for r in caplog.records)

    # Not exposed to readers through the API
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(pdir.parent))
    from ai_novel.api.server import app
    data = TestClient(app).get(f"/api/novels/{pid}/chapters/1").json()["data"]
    assert "fallbacks" not in data and "fallbacks" not in data["body"]


def test_commit_without_fallbacks_has_no_line(project):
    orch, pid, pdir = project
    orch.final_commit(pid, _result())
    assert "fallbacks:" not in (pdir / "chapters" / "CH_001.md").read_text(encoding="utf-8")


# ── init fails loudly ──────────────────────────────────────────────────────

@pytest.mark.parametrize("bad_step,step_name", [
    (0, "genre-specialist"), (1, "world-builder"),
    (2, "narrative-designer-init"), (3, "character-psychologist-init"),
])
def test_init_aborts_and_cleans_up_on_unparseable_core_step(tmp_path, bad_step, step_name):
    responses = list(INIT)
    responses[bad_step] = "I cannot comply."
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(responses))
    with pytest.raises(InitPhaseError, match=step_name):
        orch.init_project("doomed novel")
    assert not (tmp_path / "doomed_novel").exists()


def test_init_failure_keeps_preexisting_project_dir(tmp_path):
    (tmp_path / "existing").mkdir()
    (tmp_path / "existing" / "keep.txt").write_text("x")
    orch = NovelOrchestrator(tmp_path, ScriptedLLM(["nope"]))
    with pytest.raises(InitPhaseError):
        orch.init_project("existing")
    assert (tmp_path / "existing" / "keep.txt").exists()


def test_init_without_api_key_leaves_no_directory(tmp_path):
    from ai_novel.cli import LLMNotConfiguredError, MissingLLM
    orch = NovelOrchestrator(tmp_path, MissingLLM())
    with pytest.raises(LLMNotConfiguredError):
        orch.init_project("keyless novel")
    assert not (tmp_path / "keyless_novel").exists()


def test_cli_init_with_unusable_output_exits_1(tmp_path, monkeypatch, capsys):
    from ai_novel import cli
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(cli, "_build_llm", lambda: ScriptedLLM(["not json"]))
    monkeypatch.setattr("sys.argv", ["ai-novel", "init", "cli novel"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "genre-specialist" in capsys.readouterr().err
