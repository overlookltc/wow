"""Reader plot choices: voting closes when the next chapter starts, and the
winner actually reaches N4's prompt."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import BeatSheet
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.models import ReadingProgress
from ai_novel.user.store import UserStore


class RecordingLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else "{}"

    invoke = __call__


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 30}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


@pytest.fixture
def project(tmp_path):
    orch = NovelOrchestrator(tmp_path, RecordingLLM(INIT))
    pid = orch.init_project("choice novel")
    orch.confirm_project(pid)
    with patch("ai_novel.memory.l3_builder.L3Builder.index_chapter"):
        yield orch, pid, InteractService(tmp_path / pid)


def _choice(interact, pid, chapter_seq=1):
    opts = [
        PlotOption(option_id="opt_a", label="一", title="留在城中", description="", hint="→ 守城"),
        PlotOption(option_id="opt_b", label="二", title="连夜出逃", description="", hint="→ 逃亡"),
    ]
    return interact.create_plot_choice(pid, chapter_seq, "第一章", "主角该怎么办？", "", opts)


def _eligible_votes(orch, interact, pid, choice_id, option_id, n=11):
    """n readers who have read 10 chapters (weight 1.0 each) vote for option_id."""
    from ai_novel.user.models import User
    users = UserStore(orch.workspace)
    for i in range(n):
        uid = f"reader{i}"
        users.save_user(User(user_id=uid))
        users.save_progress(ReadingProgress(user_id=uid, project_id=pid, current_chapter_seq=10))
        interact.vote_plot_choice(uid, choice_id, option_id)


def _n4_prompt(orch, pid, chapter_seq):
    manifest_path = Path(orch.workspace) / pid / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data.setdefault("progress", {})["current_chapter"] = chapter_seq - 1
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    orch.llm = llm = RecordingLLM()
    orch.run_chapter_for_project(pid, chapter_seq)
    return llm.prompts[0]


def test_new_choice_deadline_is_next_generation_not_a_week(project):
    orch, pid, interact = project
    beat = BeatSheet(chapter_id="CH_001", structural_role="setup", has_plot_choice=True, plot_choice_hint="去还是留？")
    before = datetime.now(timezone.utc)
    orch.final_commit(pid, {"chapter_seq": 1, "n5_beat_sheet": beat, "n7_prose": "正文。"})
    (choice,) = interact.list_plot_choices(pid)
    # default schedule: one chapter every 24h, no time window
    assert timedelta(hours=23) < choice.deadline - before <= timedelta(hours=24, minutes=1)


def test_generating_next_chapter_closes_choice_and_feeds_winner_to_n4(project):
    orch, pid, interact = project
    # 10 chapters are published and readers are caught up at chapter 10, so
    # their votes carry full weight under the published-progress cap.
    pc = _choice(interact, pid, chapter_seq=10)
    _eligible_votes(orch, interact, pid, pc.choice_id, "opt_b")
    assert interact.get_plot_choice(pc.choice_id).deadline > datetime.now(timezone.utc)  # still open

    prompt = _n4_prompt(orch, pid, 11)

    closed = interact.get_plot_choice(pc.choice_id)
    assert (closed.status, closed.winner_option_id) == ("resolved", "opt_b")
    assert '"reader_context"' in prompt and "连夜出逃" in prompt and "→ 逃亡" in prompt


def test_indecisive_vote_defaults_to_option_a(project):
    orch, pid, interact = project
    pc = _choice(interact, pid, chapter_seq=10)
    from tests.conftest import register_users
    register_users(orch.workspace, "newcomer")
    interact.vote_plot_choice("newcomer", pc.choice_id, "opt_b")  # no reading progress: ineligible

    prompt = _n4_prompt(orch, pid, 11)

    assert interact.get_plot_choice(pc.choice_id).winner_option_id == "opt_a"
    assert "留在城中" in prompt


def test_votes_after_generation_starts_are_rejected(project):
    orch, pid, interact = project
    pc = _choice(interact, pid)
    _n4_prompt(orch, pid, 2)
    from tests.conftest import register_users
    register_users(orch.workspace, "late")
    with pytest.raises(ValueError, match="not active"):
        interact.vote_plot_choice("late", pc.choice_id, "opt_b")


def test_only_previous_chapters_choice_is_closed(project):
    orch, pid, interact = project
    older = _choice(interact, pid, chapter_seq=1)
    _n4_prompt(orch, pid, 3)  # previous chapter is 2: chapter 1's choice is left to its deadline
    assert interact.get_plot_choice(older.choice_id).status == "active"


def test_reader_context_survives_n4_output(tmp_path):
    from ai_novel.agents.nodes import make_n4_narrative
    from ai_novel.memory.l1_buffer import L1Buffer
    from ai_novel.memory.l2_store import L2Store
    from ai_novel.memory.l3_builder import L3Builder
    from ai_novel.models import ChapterState

    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    rc = {"previous_choice": {"question": "Q", "winner": "W", "hint": "H"}}
    out = make_n4_narrative(RecordingLLM(['{"branch_type": "aggressive"}']), l2, L1Buffer(tmp_path), L3Builder(tmp_path))(
        ChapterState(project_id="p1", chapter_seq=2, n4_narrative_decision={"reader_context": rc}))
    assert out["n4_narrative_decision"]["branch_type"] == "aggressive"
    assert out["n4_narrative_decision"]["reader_context"] == rc
