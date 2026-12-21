import json
from pathlib import Path
import pytest
from ai_novel.interact.service import InteractService
from ai_novel.interact.models import PlotOption, CharacterCandidate


@pytest.fixture
def svc(tmp_path: Path):
    from tests.conftest import register_users
    for project_id in ("p1", "p2"):
        project_dir = tmp_path / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": project_id}), encoding="utf-8"
        )
    register_users(tmp_path, "u1", "u2", "u3")
    return InteractService(tmp_path)


def test_create_and_get_plot_choice(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    assert pc.project_id == "p1"
    assert pc.status == "active"
    fetched = svc.get_plot_choice(pc.choice_id)
    assert fetched is not None
    assert fetched.question == "选什么？"


def test_list_plot_choices(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
    ]
    svc.create_plot_choice("p1", 1, "第一章", "Q1", "", opts)
    svc.create_plot_choice("p1", 2, "第二章", "Q2", "", opts)
    svc.create_plot_choice("p2", 1, "第一章", "Q3", "", opts)
    items = svc.list_plot_choices("p1")
    assert len(items) == 2


def test_vote_and_percent(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    result = svc.vote_plot_choice("u1", pc.choice_id, "a")
    assert result.total_votes == 1
    opt_a = next(o for o in result.options if o.option_id == "a")
    assert opt_a.vote_count == 1


def test_vote_idempotent_same_option(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.vote_plot_choice("u1", pc.choice_id, "a")
    result = svc.vote_plot_choice("u1", pc.choice_id, "a")
    assert result.total_votes == 1


def test_vote_change_option(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.vote_plot_choice("u1", pc.choice_id, "a")
    result = svc.vote_plot_choice("u1", pc.choice_id, "b")
    assert result.total_votes == 1
    opt_a = next(o for o in result.options if o.option_id == "a")
    opt_b = next(o for o in result.options if o.option_id == "b")
    assert opt_a.vote_count == 0
    assert opt_b.vote_count == 1


def test_close_plot_choice(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.vote_plot_choice("u1", pc.choice_id, "b")
    svc.vote_plot_choice("u2", pc.choice_id, "b")
    svc.vote_plot_choice("u3", pc.choice_id, "a")
    closed = svc.close_plot_choice(pc.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == "b"


def test_vote_inactive_raises(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
    ]
    pc = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.close_plot_choice(pc.choice_id)
    with pytest.raises(ValueError):
        svc.vote_plot_choice("u1", pc.choice_id, "a")


def test_character_poll_lifecycle(svc: InteractService):
    cands = [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="再见"),
    ]
    poll = svc.create_character_poll("p1", "2026-W16", "最喜欢谁？", cands)
    assert poll.status == "active"

    result = svc.vote_character_poll("u1", poll.poll_id, "c1")
    assert result.total_votes == 1
    c1 = next(c for c in result.candidates if c.candidate_id == "c1")
    assert c1.vote_count == 1


def test_character_vote_change(svc: InteractService):
    cands = [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="再见"),
    ]
    poll = svc.create_character_poll("p1", "2026-W16", "最喜欢谁？", cands)
    svc.vote_character_poll("u1", poll.poll_id, "c1")
    result = svc.vote_character_poll("u1", poll.poll_id, "c2")
    assert result.total_votes == 1
    c1 = next(c for c in result.candidates if c.candidate_id == "c1")
    c2 = next(c for c in result.candidates if c.candidate_id == "c2")
    assert c1.vote_count == 0
    assert c2.vote_count == 1


def test_heat_ranking(svc: InteractService):
    cands = [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="再见"),
    ]
    poll = svc.create_character_poll("p1", "2026-W16", "最喜欢谁？", cands)
    svc.vote_character_poll("u1", poll.poll_id, "c2")
    svc.vote_character_poll("u2", poll.poll_id, "c2")
    svc.vote_character_poll("u3", poll.poll_id, "c1")
    ranking = svc.get_heat_ranking("p1")
    assert len(ranking) == 2
    assert ranking[0]["candidate_id"] == "c2"
    assert ranking[0]["heat"] == 2


def test_vote_plot_choice_rejects_unknown_option(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    choice = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    with pytest.raises(ValueError, match="option not found"):
        svc.vote_plot_choice("u1", choice.choice_id, "bogus")

    choice = svc.get_plot_choice(choice.choice_id)
    assert choice.total_votes == 0
    assert all(opt.vote_count == 0 for opt in choice.options)


def test_vote_character_poll_rejects_unknown_candidate(svc: InteractService):
    cands = [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="再见"),
    ]
    poll = svc.create_character_poll("p1", "2026-W16", "最喜欢谁？", cands)
    with pytest.raises(ValueError, match="candidate not found"):
        svc.vote_character_poll("u1", poll.poll_id, "bogus")

    poll = svc.get_character_poll(poll.poll_id)
    assert poll.total_votes == 0
    assert all(c.vote_count == 0 for c in poll.candidates)


def test_invalid_vote_does_not_change_total_votes(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    choice = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.vote_plot_choice("u1", choice.choice_id, "a")

    with pytest.raises(ValueError, match="option not found"):
        svc.vote_plot_choice("u1", choice.choice_id, "bogus")

    choice = svc.get_plot_choice(choice.choice_id)
    assert choice.total_votes == 1
    opt_a = next(o for o in choice.options if o.option_id == "a")
    assert opt_a.vote_count == 1
    opt_b = next(o for o in choice.options if o.option_id == "b")
    assert opt_b.vote_count == 0


def test_invalid_change_vote_does_not_mutate_counts(svc: InteractService):
    opts = [
        PlotOption(option_id="a", label="A", title="方案A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="方案B", description="", hint=""),
    ]
    choice = svc.create_plot_choice("p1", 1, "第一章", "选什么？", "", opts)
    svc.vote_plot_choice("u1", choice.choice_id, "a")

    with pytest.raises(ValueError, match="option not found"):
        svc.vote_plot_choice("u1", choice.choice_id, "bogus")

    choice = svc.get_plot_choice(choice.choice_id)
    assert choice.total_votes == 1
    opt_a = next(o for o in choice.options if o.option_id == "a")
    assert opt_a.vote_count == 1
    opt_b = next(o for o in choice.options if o.option_id == "b")
    assert opt_b.vote_count == 0


def test_invalid_character_change_vote_does_not_mutate_counts(svc: InteractService):
    cands = [
        CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="你好"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="再见"),
    ]
    poll = svc.create_character_poll("p1", "2026-W16", "最喜欢谁？", cands)
    svc.vote_character_poll("u1", poll.poll_id, "c1")

    with pytest.raises(ValueError, match="candidate not found"):
        svc.vote_character_poll("u1", poll.poll_id, "bogus")

    poll = svc.get_character_poll(poll.poll_id)
    assert poll.total_votes == 1
    c1 = next(c for c in poll.candidates if c.candidate_id == "c1")
    assert c1.vote_count == 1
    c2 = next(c for c in poll.candidates if c.candidate_id == "c2")
    assert c2.vote_count == 0
