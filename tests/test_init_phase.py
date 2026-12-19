import tempfile
from pathlib import Path

from ai_novel.orchestrator.init_phase import InitPhaseRunner


class FakeLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.i = 0

    def invoke(self, prompt: str) -> str:
        if self.i < len(self.responses):
            r = self.responses[self.i]
            self.i += 1
            return r
        return "{}"


def test_init_phase_run():
    responses = [
        '{"genre": "sci-fi", "sub_genre": "cyberpunk", "tropes": ["AI rebellion"], "tone": "grim", "pov": "third", "title_candidates": ["Neon Dreams", "Silicon Souls", "Ghost in the Machine"], "logline": "A lone hacker fights an AI god.", "market_appeal": "high"}',
        '{"setting": "Neo-Tokyo 2088", "rules": ["No flying cars"], "eras": ["Post-Collapse"], "factions": ["Hackers", "Corps"], "magic_system_or_tech_level": "quantum AI", "threats": ["Surveillance state"]}',
        '{"arc": "Redemption", "volume_structure": [{"volume": 1, "chapters": 12, "summary": "Hacker discovers AI conspiracy."}], "themes": ["freedom", "identity"], "seeds": ["AI betrayal", "underground network"]}',
        '{"protagonist": {"name": "Kaito", "age": 28, "core_wound": "lost sister", "desire": "destroy the AI", "fear": "becoming machine"}, "supporting": [{"name": "Mira", "role": "mentor"}], "relationship_web": "Kaito trusts Mira, fears AI."}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        runner = InitPhaseRunner(Path(tmp), llm)
        proposal_path = runner.run("cyberpunk hacker vs AI")
        assert Path(proposal_path).exists()
        text = Path(proposal_path).read_text(encoding="utf-8")
        assert "Neon Dreams" in text
        assert "Kaito" in text
        # Verify L2 writes
        assert runner.l2.read_payload("Genre_Engine").get("genre") == "sci-fi"
        assert runner.l2.read_payload("World_Codex").get("setting") == "Neo-Tokyo 2088"
        assert runner.l2.read_payload("Story_Graph").get("arc") == "Redemption"
        assert runner.l2.read_payload("Psycho_Matrix").get("protagonist", {}).get("name") == "Kaito"
        # Verify additional L2 modules initialized
        assert runner.l2.read_payload("Voice_Fingerprints") != {}
        assert runner.l2.read_payload("Prose_Style_Guide") != {}
        assert runner.l2.read_payload("Visual_DNA") != {}
        assert runner.l2.read_payload("Thematic_Anchor") != {}


def test_init_phase_aborts_on_bad_json():
    """Unparseable core output aborts init instead of building a project on empty defaults."""
    import pytest
    from ai_novel.orchestrator.init_phase import InitPhaseError

    with tempfile.TemporaryDirectory() as tmp:
        runner = InitPhaseRunner(Path(tmp), FakeLLM(["not json", "also not json", "bad", "worse"]))
        with pytest.raises(InitPhaseError, match="genre-specialist"):
            runner.run("some direction")
        assert not (Path(tmp) / "project_proposal.md").exists()


def test_init_phase_callable_llm():
    class CallableLLM:
        def __call__(self, prompt: str) -> str:
            return '{"genre": "fantasy", "sub_genre": "epic", "tropes": [], "tone": "noble", "pov": "third", "title_candidates": ["A", "B", "C"], "logline": "x", "market_appeal": "mid"}'

    with tempfile.TemporaryDirectory() as tmp:
        runner = InitPhaseRunner(Path(tmp), CallableLLM())
        # Only run genre specialist to test callable path
        data = runner.run_genre_specialist("epic fantasy")
        assert data["genre"] == "fantasy"


def test_init_phase_proposal_handles_short_lists():
    responses = [
        '{"genre": "sci-fi", "title_candidates": ["Only One"], "logline": "x", "pov": "first", "tone": "dark"}',
        '{"setting": "Mars"}',
        '{"arc": "rise", "volume_structure": [], "themes": []}',
        '{"protagonist": {"name": "Ava"}}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        runner = InitPhaseRunner(Path(tmp), llm)
        proposal_path = runner.run("short lists")
        text = Path(proposal_path).read_text(encoding="utf-8")
        assert "- Only One" in text
        assert "- 待定" in text
        assert "第一卷粗纲（10 章）" in text
        assert "待定" in text


def test_init_phase_proposal_handles_non_list_metadata():
    responses = [
        '{"genre": "fantasy", "title_candidates": null, "logline": "y", "pov": "third", "tone": "noble"}',
        '{"setting": "Forest"}',
        '{"arc": "quest", "volume_structure": "bad", "themes": []}',
        '{"protagonist": {"name": "Elden"}}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        runner = InitPhaseRunner(Path(tmp), llm)
        proposal_path = runner.run("non list")
        text = Path(proposal_path).read_text(encoding="utf-8")
        assert "- 待定" in text
        assert "第一卷粗纲（10 章）" in text
