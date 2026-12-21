"""Follow-up regression tests for historical review batch 3 notes (PG-backed)."""
import pytest

from ai_novel.cli_wizard import _extract_json
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project, register_pg_users


def test_extract_json_prefers_objects_over_scalar_array_prefixes():
    assert _extract_json('[1] Result: {"options": ["A"]}') == {"options": ["A"]}
    assert _extract_json('Note [1] {"a": 1}') == {"a": 1}
    assert _extract_json("[1, 2]") == [1, 2]
    assert _extract_json('[{"type": "mentor"}]') == [{"type": "mentor"}]
    assert _extract_json("[[{\"a\": 1}]]") == [[{"a": 1}]]
    assert _extract_json("[1, 2] then [3, 4]") == [1, 2]
    assert _extract_json("[]") == []
    assert _extract_json("no json [x]") is None


def test_auto_create_interactions_is_idempotent(pg_pool):
    create_project("proj_a", status="serializing", title="Book A", genre="g", progress={"current_chapter": 5})
    orch = NovelOrchestrator(llm=None)
    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="setup",
        has_plot_choice=True,
        plot_choice_hint="关键抉择",
    )
    state = ChapterState(project_id="proj_a", chapter_seq=1, n5_beat_sheet=beat)

    orch._auto_create_interactions("proj_a", 1, state)
    svc = InteractService()
    choices = svc.list_plot_choices("proj_a")
    assert len(choices) == 1
    assert choices[0].project_id == "proj_a"
    assert choices[0].question == "关键抉择"

    # Idempotent on retry.
    orch._auto_create_interactions("proj_a", 1, state)
    assert len(svc.list_plot_choices("proj_a")) == 1

    state2 = ChapterState(project_id="proj_a", chapter_seq=2, n5_beat_sheet=beat)
    orch._auto_create_interactions("proj_a", 2, state2)
    choices = svc.list_plot_choices("proj_a")
    assert len(choices) == 2
    assert all(c.project_id == "proj_a" for c in choices)


def test_apply_reader_decisions_reads_current_project_choices_and_polls(pg_pool):
    create_project("folder_a", status="serializing", title="Book A", genre="g", progress={"current_chapter": 5})
    svc = InteractService()
    choice = svc.create_plot_choice(
        "folder_a",
        1,
        "CH_001",
        "Q?",
        "",
        [
            PlotOption(option_id="opt_a", label="A", title="Option A", description="", hint="→ A"),
            PlotOption(option_id="opt_b", label="B", title="Option B", description="", hint="→ B"),
        ],
    )
    poll = svc.create_character_poll(
        "folder_a",
        "2026-W01",
        "Who?",
        [
            CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote=""),
            CharacterCandidate(candidate_id="c2", name="Su", role="配角", quote=""),
        ],
    )
    register_pg_users("u1", "u2")
    svc.vote_character_poll("u1", poll.poll_id, "c1")
    svc.vote_character_poll("u2", poll.poll_id, "c1")

    orch = NovelOrchestrator(llm=None)
    state = ChapterState(project_id="folder_a", chapter_seq=2)
    orch._apply_reader_decisions("folder_a", 2, state)

    closed = svc.get_plot_choice(choice.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == "opt_a"
    ctx = state.n4_narrative_decision.get("reader_context", {})
    assert ctx["previous_choice"]["question"] == "Q?"
    assert ctx["previous_choice"]["winner"] == "Option A"
    assert ctx["character_popularity"]["top"] == [
        {"name": "Lin", "role": "主角", "votes": 2}
    ]


def test_app_reader_interactions_fail_safely_for_missing_or_invalid_ids(pg_pool):
    orch = NovelOrchestrator(llm=None)
    beat = BeatSheet(
        chapter_id="CH_001",
        structural_role="setup",
        has_plot_choice=True,
        plot_choice_hint="Q?",
    )

    state = ChapterState(project_id="missing", chapter_seq=2)
    with pytest.raises(ValueError):
        orch._apply_reader_decisions("missing", 2, state)
    with pytest.raises(ValueError):
        orch._apply_reader_decisions("../escape", 2, state)

    state2 = ChapterState(project_id="missing", chapter_seq=1, n5_beat_sheet=beat)
    with pytest.raises(ValueError):
        orch._auto_create_interactions("missing", 1, state2)
    with pytest.raises(ValueError):
        orch._auto_create_interactions("../escape", 1, state2)
