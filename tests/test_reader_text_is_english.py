"""Everything the program itself writes, for readers or for the operator, is English."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from ai_novel import cli
from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.service import InteractService
from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
from ai_novel.memory.l1_compressor import _shorten
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import BeatSheet, ChapterSummary
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.user.models import User
from tests._pg_helpers import create_chapter, create_project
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


# ── what the operator sees ────────────────────────────────────────────

def test_source_code_holds_no_chinese_text():
    root = Path(__file__).resolve().parents[1]
    files = [*(root / "src").rglob("*.py"), *(root / "scripts").glob("*.py"), *(root / "scripts").glob("*.sh")]
    assert len(files) > 50
    assert [str(f.relative_to(root)) for f in files if re.search("[\u4e00-\u9fff]", f.read_text(encoding="utf-8"))] == []


def _run_cli(monkeypatch, pg_test_url: str, argv: list[str], answers: list[str]) -> str:
    """Run a command, answer its questions, and return the questions."""
    asked: list[str] = []
    replies = iter(answers)
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    monkeypatch.setattr(sys, "argv", ["ai-novel", *argv])
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or next(replies))
    cli.main()
    assert next(replies, None) is None
    return "\n".join(asked)


@pytest.mark.parametrize("argv", [["confirm"], ["config"], ["continue"], ["delete"], ["maintain"], ["interact", "poll", "create"]])
def test_commands_ask_for_a_novel_in_english(pg_pool, pg_test_url, monkeypatch, capsys, argv):
    create_project("one", status="serializing", title="Low Tide", progress={"current_chapter": 1})
    create_project("two", status="serializing", title="Fog", progress={"current_chapter": 2})
    asked = _run_cli(monkeypatch, pg_test_url, argv, ["q"])
    out = capsys.readouterr().out
    assert "Choose a novel" in out and "| 1 chapter\n" in out and "| 2 chapters\n" in out
    assert "q to quit" in asked and not CJK.search(asked + out)


def test_config_questions_are_english_and_blank_keeps_the_settings(pg_pool, pg_test_url, monkeypatch, capsys):
    schedule = {"preferred_time_window": "08:00-12:00", "max_chapters_per_day": 2}
    create_project("one", status="serializing", title="Low Tide", schedule=schedule)
    before = ProjectRepository().get("one")
    asked = _run_cli(monkeypatch, pg_test_url, ["config", "one"], ["", "", ""])
    assert asked.count("blank to keep") == 3 and not CJK.search(asked + capsys.readouterr().out)
    after = ProjectRepository().get("one")
    assert (after.title, after.schedule) == (before.title, before.schedule)


@pytest.mark.parametrize(("answer", "deleted"), [("DELETE", True), ("delete", False), ("yes", False), ("y", False), ("", False)])
def test_only_the_word_delete_in_capitals_deletes(pg_pool, pg_test_url, monkeypatch, capsys, answer, deleted):
    create_project("one", title="Low Tide")
    create_chapter("one", 1)
    asked = _run_cli(monkeypatch, pg_test_url, ["delete", "one"], [answer])
    out = capsys.readouterr().out
    assert 'Type "DELETE" to confirm' in asked and "cannot be undone" in out and not CJK.search(asked + out)
    assert ("Deleted project" in out, "Canceled." in out) == (deleted, not deleted)
    assert (ProjectRepository().get("one") is None) is deleted


def test_status_table_is_english_and_its_columns_line_up(pg_pool):
    for status in ("init", "serializing", "suspended", "completed"):
        create_project(
            status, status=status, title="The Quiet Librarian of Harbor Street", schedule={"preferred_time_window": "08:00-12:00"},
            progress={"current_chapter": 120, "total_published_words": 312_400},
        )
    header, _, *rows = TimeSlottedScheduler().get_status_table().splitlines()
    assert [row[27:38].strip() for row in rows] == ["Unconfirmed", "Serializing", "Suspended", "Completed"]
    starts = [match.start() for match in re.finditer(r"(?<=  )\S|(?<=^ )\S", header)]
    assert len(starts) == 8
    for row in rows:
        assert not CJK.search(row) and "120/312.4K" in row
        assert all(row[start] != " " and row[start - 1] == " " for start in starts), row


def test_summary_from_beats_reads_as_sentences():
    beats = ["Nora finds the key", "Dale lies. ", 'Ruth says "No."', " ", "Who called?"]
    summary = derive_chapter_summary({"key_beats": beats}, None, "CH_001").summary_200
    assert summary == 'Nora finds the key. Dale lies. Ruth says "No." Who called?'
    assert _shorten(summary, 35) == "Nora finds the key. Dale lies."
