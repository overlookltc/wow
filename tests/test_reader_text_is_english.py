"""Everything a reader can see that the program writes itself is English."""
from __future__ import annotations

import json
import re

import pytest

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.service import InteractService
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import BeatSheet, ChapterSummary
from ai_novel.user.models import User
from tests.test_chapter_retry import new_project

CJK = re.compile("[\u3000-\u9fff\uff00-\uffef]")


def _commit(orch, pid: str, seq: int = 1, prose: str = "Rain fell on the quay.", title: str = "", **beat) -> None:
    result = {
        "chapter_seq": seq, "n7_prose": prose,
        "n5_beat_sheet": BeatSheet(chapter_id=f"CH_{seq:03d}", structural_role="setup", **beat),
    }
    if title:
        result["chapter_summary"] = ChapterSummary(chapter_id=f"CH_{seq:03d}", title=title)
    orch.final_commit(pid, result)


def test_defaults_shown_to_readers_are_english(pg_pool):
    orch, pid = new_project()
    _commit(orch, pid, has_plot_choice=True)
    project = ProjectRepository().get(pid)
    choices = InteractService().list_plot_choices(pid)
    shown = [
        ChapterRepository().get(pid, 1).title, project.season, project.update_schedule, User(user_id="u").nickname,
        *(choice.model_dump_json() for choice in choices),
    ]
    assert choices and shown[0] == "Chapter 1"
    assert [text for text in shown if CJK.search(text)] == []


def test_character_poll_is_english(pg_pool):
    orch, pid = new_project()
    store = L2Store(pid)
    doc = store.read("Psycho_Matrix")
    doc.payload = {"protagonist": {"name": "Nora"}, "supporting": [{"name": "Dale", "role": None}]}
    store.write(doc)
    poll = orch._create_character_poll(pid, "2026-W30", InteractService())
    assert poll is not None
    assert poll.candidates[0].role == "Protagonist" and not CJK.search(json.dumps(poll.model_dump(mode="json"), ensure_ascii=False))


def test_words_are_counted_as_words(pg_pool):
    orch, pid = new_project()
    _commit(orch, pid, prose="Rain fell on the quay.\n\nNora didn't look up.")
    _commit(orch, pid, 2, prose="She left.")
    assert ChapterRepository().get(pid, 1).word_count == 9
    assert ProjectRepository().get(pid).progress["total_published_words"] == 11


@pytest.mark.parametrize(("title", "prose", "expected"), [("Fog", "Rain.", "Fog"), ("", "# Low Tide\n\nRain.", "Low Tide")])
def test_plot_choice_carries_the_published_title(pg_pool, title, prose, expected):
    orch, pid = new_project()
    _commit(orch, pid, title=title, prose=prose, has_plot_choice=True)
    [choice] = InteractService().list_plot_choices(pid)
    assert choice.chapter_title == ChapterRepository().get(pid, 1).title == expected
