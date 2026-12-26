import pytest

from ai_novel.orchestrator.init_phase import InitPhaseError, InitPhaseRunner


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
    llm = FakeLLM(responses)
    runner = InitPhaseRunner("init_test", llm)
    proposal = runner.run("cyberpunk hacker vs AI")
    assert "Neon Dreams" in proposal
    assert "Kaito" in proposal
    # Verify L2 writes in staging store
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
    runner = InitPhaseRunner("init_bad", FakeLLM(["not json", "also not json", "bad", "worse"]))
    with pytest.raises(InitPhaseError, match="genre-specialist"):
        runner.run("some direction")


def test_init_phase_callable_llm():
    class CallableLLM:
        def __call__(self, prompt: str) -> str:
            return '{"genre": "fantasy", "sub_genre": "epic", "tropes": [], "tone": "noble", "pov": "third", "title_candidates": ["A", "B", "C"], "logline": "x", "market_appeal": "mid"}'

    runner = InitPhaseRunner("init_callable", CallableLLM())
    data = runner.run_genre_specialist("epic fantasy")
    assert data["genre"] == "fantasy"


def test_init_phase_proposal_handles_short_lists():
    responses = [
        '{"genre": "sci-fi", "title_candidates": ["Only One"], "logline": "x", "pov": "first", "tone": "dark"}',
        '{"setting": "Mars"}',
        '{"arc": "rise", "volume_structure": [], "themes": []}',
        '{"protagonist": {"name": "Ava"}}',
    ]
    llm = FakeLLM(responses)
    runner = InitPhaseRunner("init_short", llm)
    text = runner.run("short lists")
    assert "- Only One" in text
    assert "- TBD" in text
    assert "Volume 1 Outline (10 chapters)" in text
    assert "TBD" in text


def test_init_phase_proposal_handles_non_list_metadata():
    responses = [
        '{"genre": "fantasy", "title_candidates": null, "logline": "y", "pov": "third", "tone": "noble"}',
        '{"setting": "Forest"}',
        '{"arc": "quest", "volume_structure": "bad", "themes": []}',
        '{"protagonist": {"name": "Elden"}}',
    ]
    llm = FakeLLM(responses)
    runner = InitPhaseRunner("init_nonlist", llm)
    text = runner.run("non list")
    assert "- TBD" in text
    assert "Volume 1 Outline (10 chapters)" in text


def test_init_phase_preserves_character_appearance():
    protag_look = "Sharp jaw, broad shoulders, low voice, favors a worn wool coat."
    support_look = "Tall and slight, ink-stained fingers, brisk walk, dry laugh."
    responses = [
        '{"genre": "mystery", "title_candidates": ["A", "B", "C"], "logline": "x"}',
        '{"setting": "A rainy port town"}',
        '{"arc": "truth", "volume_structure": [{"volume": 1, "chapters": 10}], "themes": ["trust"]}',
        (
            '{"protagonist": {"name": "Nora", "age": "32", "role": "clerk", '
            f'"appearance": "{protag_look}"}}, '
            '"supporting": [{"name": "Dale", "age": "40", "role": "skipper", '
            f'"appearance": "{support_look}"}}], "relationship_web": "Old neighbors."}}'
        ),
    ]
    runner = InitPhaseRunner("init_appearance", FakeLLM(responses))
    runner.run("port town mystery")
    psycho = runner.l2.read_payload("Psycho_Matrix")
    assert psycho["protagonist"]["appearance"] == protag_look
    assert psycho["supporting"][0]["appearance"] == support_look
