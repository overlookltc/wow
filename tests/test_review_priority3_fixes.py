"""Regression tests for Priority 3 review fixes (PG-backed)."""
import inspect
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from ai_novel.api.routes import chapters, choices, novels, polls, stats, users
from ai_novel.api.server import app
from ai_novel.cli_wizard import _extract_json
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import EnhancedDirection
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.models import ReadingProgress, User, UserInteraction
from ai_novel.user.service import UserService
from tests._pg_helpers import create_chapter, create_project


def test_blocking_routes_are_sync():
    for fn in (
        novels.list_novels,
        novels.get_novel_profile,
        chapters.list_chapters,
        chapters.get_latest_chapter,
        chapters.get_chapter,
        choices.get_current_choice,
        choices.vote_choice,
        choices.get_last_resolved_choice,
        polls.get_current_poll,
        polls.get_recent_polls,
        polls.vote_poll,
        polls.get_heat_ranking,
        polls.get_battle_ranking,
        stats.get_stats,
        users.create_user,
        users.get_user,
        users.update_progress,
        users.get_progress,
        users.get_interactions,
    ):
        assert not inspect.iscoroutinefunction(fn), f"{fn.__name__} should be sync"


def test_api_zero_vote_poll_and_battle_ranking(pg_pool):
    client = TestClient(app)

    create_project("init_only", status="init", title="Init", genre="g")
    create_project("proj_a", status="serializing", title="Book A", genre="g", progress={"current_chapter": 2})
    create_chapter("proj_a", seq=1, title="第一章", content="chapter one")

    svc = InteractService()
    closed_poll = svc.create_character_poll(
        "proj_a", "2026-W01", "Who?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )
    svc.create_character_poll(
        "proj_a", "2026-W02", "Who next?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )
    assert closed_poll.poll_id

    listed_ch = client.get("/api/novels/proj_a/chapters").json()["data"]["chapters"]
    assert [c["seq"] for c in listed_ch] == [1]

    create_project("proj_match", status="serializing", title="Book M", genre="g")
    svc.create_character_poll(
        "proj_match", "2026-W01", "Who?",
        [CharacterCandidate(candidate_id="c1", name="Su", role="主角", quote="")],
    )
    svc.create_character_poll(
        "proj_match", "2026-W02", "Who?",
        [CharacterCandidate(candidate_id="c1", name="Su", role="主角", quote="")],
    )
    recent = client.get("/api/novels/proj_match/polls/recent").json()["data"]
    assert len(recent) == 1
    assert recent[0]["options"][0]["winner"] is False

    heat = client.get("/api/novels/proj_match/heat-ranking").json()["data"]["ranking"]
    assert heat[0]["weeks_won"] == 0

    battle = client.get("/api/battle-ranking")
    assert battle.status_code == 200
    novels_in_battle = {item["novel"] for item in battle.json()["data"]["raw_ranking"]}
    assert "Book A" in novels_in_battle


def test_progress_rejects_ahead_of_published_and_vote_weight_caps(pg_pool):
    create_project("book", status="serializing", title="Book", genre="g", progress={"current_chapter": 4})
    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    uid, headers = created["user_id"], {"X-User-Token": created["api_token"]}

    ahead = client.post(
        f"/api/users/{uid}/progress",
        json={"project_id": "book", "chapter_seq": 10, "percent": 50},
        headers=headers,
    )
    assert ahead.status_code == 400

    ok = client.post(
        f"/api/users/{uid}/progress",
        json={"project_id": "book", "chapter_seq": 4, "percent": 50},
        headers=headers,
    )
    assert ok.status_code == 200

    svc = UserService()
    interact = InteractService()
    choice = interact.create_plot_choice(
        "book", 4, "CH_004", "Q?", "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
    )
    for i in range(10):
        voter = f"inflated_{i}"
        svc.store.save_user(User(user_id=voter))
        svc.store.save_progress(ReadingProgress(user_id=voter, project_id="book", current_chapter_seq=10))
        interact.vote_plot_choice(voter, choice.choice_id, "opt_a")
    effective, _ = NovelOrchestrator(None)._resolve_plot_choice(choice)
    assert effective is False


def test_pg_utc_triggers_and_atomic_upsert(pg_pool):
    create_project("book")
    svc = UserService()
    svc.store.save_user(User(user_id="u1"))
    svc.update_progress("u1", "book", 1, "c1", 10)
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE reading_progress SET percent = 20 WHERE user_id = 'u1' AND project_id = 'book'"
        )
    prog = svc.get_progress("u1", "book")
    assert prog is not None
    assert prog.last_read_at.tzinfo is not None

    svc.upsert_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="book", choice_id="pc1", status="A"
    ))
    svc.upsert_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="book", choice_id="pc1", status="B"
    ))
    items = svc.list_interactions("u1")
    assert len(items) == 1
    assert items[0].status == "B"


def test_wizard_extract_json_array_and_enhanced_direction_init(pg_pool):
    parsed = _extract_json('```json\n[{"type": "mentor", "why": "guides", "example": "Old Li"}]\n```')
    assert isinstance(parsed, list) and parsed[0]["type"] == "mentor"

    ed_sub_only = EnhancedDirection(story_seed="Seed", sub_genre="hard sci-fi")
    assert ed_sub_only.to_direction_string() == "Seed | Genre: hard sci-fi"
    assert EnhancedDirection(sub_genre="noir").to_direction_string() == "Genre: noir"

    prompts_seen: list[str] = []
    init_responses = [
        '{"genre": "mystery", "title_candidates": ["Book"], "logline": "L", "tropes": []}',
        '{"setting": "S"}',
        '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 8}], "seeds": []}',
        '{"protagonist": {"name": "Lin"}, "supporting": []}',
    ]

    class CaptureLLM:
        def invoke(self, prompt: str) -> str:
            prompts_seen.append(prompt)
            return init_responses.pop(0) if init_responses else "{}"

        __call__ = invoke

    ed = EnhancedDirection(
        story_seed="Clockmaker mystery",
        genre="mystery",
        pov="第一人称",
        volume_count=2,
        protagonist_flaw="memory loss",
    )
    NovelOrchestrator(CaptureLLM()).init_project(ed)
    assert "第一人称" in prompts_seen[0]
    assert "preferred_volumes" in prompts_seen[2]
    assert "memory loss" in prompts_seen[3]


def test_shell_scripts_syntax_and_updates():
    repo_root = Path(__file__).resolve().parents[1]
    smoke = repo_root / "scripts" / "run_local_prod_smoke.sh"
    setup = repo_root / "scripts" / "setup_local_prod_env.sh"
    assert subprocess.run(["bash", "-n", str(smoke)], check=False).returncode == 0
    assert subprocess.run(["bash", "-n", str(setup)], check=False).returncode == 0
    assert "X-User-Token" in smoke.read_text(encoding="utf-8")
    setup_text = setup.read_text(encoding="utf-8")
    assert "deepseek-flash" in setup_text
    assert "chmod 600" in setup_text
