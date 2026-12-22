"""A new book's ID is short, plain English, because readers see it in links."""
import re

import pytest

from ai_novel import cli
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.models import EnhancedDirection
from ai_novel.orchestrator.app import NovelOrchestrator, ProjectAlreadyExists
from ai_novel.utils import project_id_from

IDEA = "Cozy mystery for US readers. First-person narrator, a small-town librarian."


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        return "{}"

    __call__ = invoke


@pytest.mark.parametrize("text, expected", [
    ("fog city case", "fog_city_case"),
    ("kept_novel", "kept_novel"),
    ("The Quiet Librarian", "the_quiet_librarian"),
    ("Nell's café — a small-town mystery!", "nells_cafe_a_small-town_mystery"),
    ("Nell’s 9:40 train", "nells_9_40_train"),
    ("Señora Muñoz's naïve lie", "senora_munozs_naive_lie"),
    ("a clerk finds an extra person on the store camera", "a_clerk_finds_an_extra_person_on_the"),
    ("图书馆 library 1911", "library_1911"),
    ("../../etc/passwd\x00", "etc_passwd"),
    ("x" * 60, "x" * 40),
    ("x" * 39 + "-yz", "x" * 39),
])
def test_id_is_plain_english_cut_between_words(text, expected):
    assert project_id_from(text) == expected


@pytest.mark.parametrize("text", ["图书馆的秘密", "!!!", "", "\ud800"])
def test_idea_without_english_words_gets_a_fixed_id_of_its_own(text):
    found = project_id_from(text)
    assert re.fullmatch(r"untitled_[0-9a-f]{8}", found) and found == project_id_from(text)
    assert found != project_id_from(text + "?")


def test_author_can_name_the_id(pg_pool):
    orch = NovelOrchestrator(llm=CountingLLM())
    assert orch.init_project_with_proposal(IDEA)[0] == "cozy_mystery_for_us_readers_first-person"
    assert orch.init_project_with_proposal(IDEA, "Quiet Librarian")[0] == "quiet_librarian"
    seed = EnhancedDirection(story_seed="A lighthouse keeper vanishes", genre="Mystery")
    assert orch.init_project_with_proposal(seed)[0] == "a_lighthouse_keeper_vanishes"
    assert orch.init_project_with_proposal(seed, "keeper")[0] == "keeper"


def test_second_book_with_the_same_opening_is_refused_before_any_call_and_told_how_to_go_on(pg_pool):
    NovelOrchestrator(llm=CountingLLM()).init_project(IDEA)
    llm = CountingLLM()
    with pytest.raises(ProjectAlreadyExists, match="--id"):
        NovelOrchestrator(llm=llm).init_project(IDEA + " Another plot.")
    assert llm.calls == 0


@pytest.mark.parametrize("wizard", [False, True])
def test_init_command_takes_an_id(pg_pool, monkeypatch, capsys, wizard):
    monkeypatch.setattr(cli, "_build_llm", CountingLLM)
    monkeypatch.setattr("ai_novel.cli_wizard.InitWizard.run", lambda self: EnhancedDirection(story_seed=IDEA))
    monkeypatch.setattr("sys.argv", ["ai-novel", "init", "--id", "night_clerk", *([] if wizard else IDEA.split())])
    cli._main()
    assert "Initialized project: night_clerk" in capsys.readouterr().out
    assert [p.project_id for p in ProjectRepository().list_all()] == ["night_clerk"]
