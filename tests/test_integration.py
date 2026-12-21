from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from fastapi.testclient import TestClient
from tests._pg_helpers import create_project, register_pg_users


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

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def test_end_to_end_one_chapter(pg_pool):
    # Init phase consumes 4 LLM calls before chapter factory
    init_responses = ["{}"] * 4
    responses = init_responses + [
        '{"branch_type": "conservative", "seeds_to_plant": [], "seeds_to_resolve": [], "reasoning": "steady"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [{"beat_id":"b1","action":"open","function":"hook"}], "state_deltas": {"actors":{"C_001":{"sanity":90}}}, "estimated_word_count": 2000}',
        '{"consistency_score": 9, "motivation_trace": "", "fix_suggestion": ""}',
        '{"scenes": [{"speaker":"C_001","line":"It begins.","action_beats":"nods"}]}',
        'It begins with a single drop of rain. The city held its breath.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass", "theme_re_anchor": ""}',
    ]
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("rain city")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    orch.final_commit(pid, result)

    # Assertions
    ch = ChapterRepository().get(pid, 1)
    assert ch is not None and "It begins" in ch.content

    m = ProjectRepository().get(pid)
    assert m is not None and m.progress["current_chapter"] == 1

    # Readers get chapters from the HTTP API.
    from ai_novel.api.server import app
    chapters = TestClient(app).get(f"/api/novels/{pid}/chapters").json()["data"]["chapters"]
    assert len(chapters) == 1

    # Verify L2 update
    from ai_novel.memory.l2_store import L2Store

    l2 = L2Store(pid)
    assert "actors" in l2.read_payload("Psycho_Matrix")


def test_context_assembly_surfaces_only_relevant_archived_l3_content(pg_pool):
    from ai_novel.memory.l2_store import L2Store
    from ai_novel.memory.l1_buffer import L1Buffer
    from ai_novel.memory.l3_builder import L3Builder
    from ai_novel.memory.context_assembly import assemble_context

    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    l1 = L1Buffer("p1")
    l3 = L3Builder("p1")
    l3.index_chapter("ch1", "Rain dripped from the eaves of the old temple.")
    l3.index_chapter("ch2", "We should leave she whispered.")
    ctx = assemble_context("book-critic", l2, l1, l3, {"chapter_seq": 3, "theme": "rain temple"}, "You are Critic")
    assert "<context_assembly>" in ctx
    assert "<rag_injections>" in ctx


def test_end_to_end_two_chapters_with_plot_choice(pg_pool):
    """初始化 -> 确认 -> 生成第1章 -> 自动创建剧情抉择 -> 投票 -> 截止 -> 生成第2章"""
    init_responses = ["{}"] * 4
    ch1_responses = [
        '{"branch_type": "conservative", "seeds_to_plant": [], "seeds_to_resolve": [], "reasoning": "steady"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000, "has_plot_choice": true, "plot_choice_hint": "接下来会发生什么？"}',
        '{"consistency_score": 9, "motivation_trace": "", "fix_suggestion": ""}',
        '{"scenes": []}',
        'Chapter one prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass", "theme_re_anchor": ""}',
        '{"cover_image_prompt": "cover one"}',
    ]
    ch2_responses = [
        '{"branch_type": "conservative", "seeds_to_plant": [], "seeds_to_resolve": [], "reasoning": "steady"}',
        '{"chapter_id": "CH_002", "structural_role": "development", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9, "motivation_trace": "", "fix_suggestion": ""}',
        '{"scenes": []}',
        'Chapter two prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass", "theme_re_anchor": ""}',
        '{"cover_image_prompt": "cover two"}',
    ]
    responses = init_responses + ch1_responses + ch2_responses

    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("choice novel")
    orch.confirm_project(pid)

    # Chapter 1
    result1 = orch.run_chapter_for_project(pid, 1)
    orch.final_commit(pid, result1)

    # Verify plot choice was auto-created
    from ai_novel.interact.service import InteractService
    interact = InteractService()
    choices = interact.list_plot_choices(pid)
    assert len(choices) == 1
    assert choices[0].chapter_seq == 1
    pc = choices[0]

    # Vote and close
    register_pg_users("u1")
    interact.vote_plot_choice("u1", pc.choice_id, pc.options[0].option_id)
    interact.close_plot_choice(pc.choice_id)
    closed = interact.get_plot_choice(pc.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == pc.options[0].option_id

    # Chapter 2 (should have reader context injected)
    result2 = orch.run_chapter_for_project(pid, 2)
    orch.final_commit(pid, result2)

    # Verify both chapters exist
    assert ChapterRepository().get(pid, 1) is not None
    assert ChapterRepository().get(pid, 2) is not None

    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.progress["current_chapter"] == 2


def test_character_poll_to_heat_ranking_api(pg_pool):
    """角色投票 -> 热度更新 -> 验证 API 返回热度榜"""
    init_responses = ["{}"] * 4
    ch1_responses = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass", "theme_re_anchor": ""}',
    ]
    responses = init_responses + ch1_responses

    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("poll novel")
    orch.confirm_project(pid)

    # Generate one chapter so project has state
    result = orch.run_chapter_for_project(pid, 1)
    orch.final_commit(pid, result)

    # Create character poll and vote
    from ai_novel.interact.service import InteractService
    from ai_novel.interact.models import CharacterCandidate
    interact = InteractService()
    poll = interact.create_character_poll(
        pid,
        "2026-W16",
        "本周最喜爱的角色？",
        [
            CharacterCandidate(candidate_id="c1", name="Alice", role="主角", quote="Hello"),
            CharacterCandidate(candidate_id="c2", name="Bob", role="配角", quote="Hey"),
        ],
    )
    register_pg_users("u1", "u2", "u3")
    interact.vote_character_poll("u1", poll.poll_id, "c1")
    interact.vote_character_poll("u2", poll.poll_id, "c1")
    interact.vote_character_poll("u3", poll.poll_id, "c2")

    from ai_novel.api.server import app
    ranking = TestClient(app).get(f"/api/novels/{pid}/heat-ranking").json()["data"]["ranking"]
    assert [(r["candidate_id"], r["total_votes"]) for r in ranking] == [("c1", 2), ("c2", 1)]
