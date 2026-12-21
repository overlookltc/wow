from datetime import datetime, timezone, timedelta
from unittest.mock import patch

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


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


def test_publishing_queue(pg_pool):
    create_project("p1")
    q = QueueRepository()
    q.add("p1", datetime.now(timezone.utc) - timedelta(minutes=1))
    item = q.pop_ready()
    assert item is not None
    assert item["project_id"] == "p1"


def test_publishing_queue_empty(pg_pool):
    q = QueueRepository()
    assert q.pop_ready() is None


def test_queue_add_idempotent_no_duplicates(pg_pool):
    """Adding the same project twice should not create duplicate pending items."""
    create_project("p1")
    q = QueueRepository()
    now = datetime.now(timezone.utc) - timedelta(minutes=1)
    q.add("p1", now)
    q.add("p1", now)
    pending = [i for i in q.list_all() if i["project_id"] == "p1" and i["status"] == "pending"]
    assert len(pending) == 1


def test_queue_complete_and_reschedule(pg_pool):
    """Completing a run and rescheduling should leave exactly one pending item."""
    create_project("p1")
    q = QueueRepository()
    now = datetime.now(timezone.utc) - timedelta(minutes=1)
    q.add("p1", now)
    item = q.pop_ready()
    assert item is not None
    q.complete("p1")
    running = [i for i in q.list_all() if i["project_id"] == "p1" and i["status"] == "running"]
    assert len(running) == 0
    q.add("p1", now + timedelta(hours=24))
    pending = [i for i in q.list_all() if i["project_id"] == "p1" and i["status"] == "pending"]
    assert len(pending) == 1


def test_orchestrator_init_and_confirm(pg_pool):
    llm = FakeLLM()
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("cyberpunk cultivation")
    assert ProjectRepository().get(pid) is not None
    result = orch.confirm_project(pid)
    assert result["status"] == "confirmed"
    assert result["project_id"] == pid


def test_final_commit_writes_chapter(pg_pool):
    init_responses = [
        '{"genre": "sci-fi", "sub_genre": "cyberpunk", "tropes": ["AI rebellion"], "tone": "grim", "pov": "third", "title_candidates": ["Neon Dreams", "Silicon Souls", "Ghost in the Machine"], "logline": "A lone hacker fights an AI god.", "market_appeal": "high"}',
        '{"setting": "Neo-Tokyo 2088", "rules": ["No flying cars"], "eras": ["Post-Collapse"], "factions": ["Hackers", "Corps"], "magic_system_or_tech_level": "quantum AI", "threats": ["Surveillance state"]}',
        '{"arc": "Redemption", "volume_structure": [{"volume": 1, "chapters": 12, "summary": "Hacker discovers AI conspiracy."}], "themes": ["freedom", "identity"], "seeds": ["AI betrayal", "underground network"], "active_seeds": ["AI betrayal"]}',
        '{"protagonist": {"name": "Kaito", "age": 28, "core_wound": "lost sister", "desire": "destroy the AI", "fear": "becoming machine", "linguistic_fingerprint": "terse hacker slang"}, "supporting": [{"name": "Mira", "role": "mentor"}], "relationship_web": "Kaito trusts Mira, fears AI."}',
    ]
    responses = init_responses + [
        '{"branch_type": "conservative", "seeds_to_plant": ["new_seed"], "seeds_to_resolve": ["AI betrayal"]}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {"actors": {"C_001": {"sanity": 50}}}, "estimated_word_count": 2000}',
        '{"consistency_score": 9, "character_states": {"Kaito": {"mood": "determined", "linguistic_fingerprint_update": "more terse"}}}',
        '{"scenes": [{"dialog": "Hello"}, {"dialog": "World"}]}',
        'Hello world.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass", "theme_re_anchor指令": "deepen isolation theme", "golden_lines": ["A brilliant line."]}',
        '{"cover_image_prompt": "test", "visual_style_dna": {"art_style": "cyberpunk", "color_palette": "neon"}}',
    ]
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("test novel")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    with patch("ai_novel.orchestrator.app.L3Builder.index_chapter") as mock_index:
        orch.final_commit(pid, result)
        assert mock_index.called
        calls = mock_index.call_args_list
        assert len(calls) >= 1
        assert calls[0].args[0] == "CH_001"

    chapter = ChapterRepository().get(pid, 1)
    assert chapter is not None
    assert "Hello world." in chapter.content
    assert chapter.published_at.tzinfo is not None

    from ai_novel.memory.l2_store import L2Store
    l2 = L2Store(pid)

    # L2 write-backs — check seed_pool
    sg = l2.read_payload("Story_Graph")
    pool = sg.get("seed_pool", {})
    seed_titles = [s.get("title", "") for s in pool.get("seeds", [])]
    resolved_titles = [s.get("title", "") for s in pool.get("seeds", []) if s.get("status") == "resolved"]
    assert "new_seed" in seed_titles or any("new_seed" in t for t in seed_titles)
    assert any("AI betrayal" in t for t in resolved_titles)

    pm = l2.read_payload("Psycho_Matrix")
    assert pm.get("protagonist", {}).get("runtime_state", {}).get("mood") == "determined"

    vf = l2.read_payload("Voice_Fingerprints")
    assert any(u.get("character") == "Kaito" for u in vf.get("updates", []))

    ta = l2.read_payload("Thematic_Anchor")
    assert ta.get("last_re_anchor指令") == "deepen isolation theme"
    assert "A brilliant line." in ta.get("golden_lines_archive", [])

    vd = l2.read_payload("Visual_DNA")
    assert vd.get("art_style") == "cyberpunk"


def test_run_chapter_circuit_breaker(pg_pool):
    single_round = [
        '{"branch_type": "conservative"}',  # n4
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',  # n5
        '{"consistency_score": 9}',  # n3
        '{"scenes": []}',  # n6
        'Bad prose.',  # n7
        '{"verdict": "Reject", "scores": {"logic_consistency": 5, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',  # n8
    ]  # N8 Reject ends the attempt: N9/N10 are not called
    responses = ["{}"] * 4 + single_round * 3
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("breaker test")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    assert result["reject_count"] == 3
    assert llm.i == len(responses)
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.status == "suspended"
    assert manifest.quality_gate["last_failure_kind"] == "quality"
    assert [f["reviewer"] for f in manifest.quality_gate["failed_attempts"]] == ["N8"] * 3


def test_run_chapter_pass_no_retry(pg_pool):
    init_responses = ['{}'] * 4
    responses = init_responses + [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Good prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("pass test")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    assert result["reject_count"] == 0
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.status == "serializing"
    assert ChapterRepository().get(pid, 1) is None  # final_commit not called yet


def test_run_scheduled_projects(pg_pool):
    init_responses = ["{}"] * 4
    responses = init_responses + [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Scheduled prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("scheduled novel")
    orch.confirm_project(pid)
    result = orch.run_single_cycle()
    assert result["project_id"] == pid
    assert result["chapter_seq"] == 1
    assert result["status"] == "generated"
    ch = ChapterRepository().get(pid, 1)
    assert ch is not None and "Scheduled prose." in ch.content
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.progress["current_chapter"] == 1
    results = orch.run_scheduled_projects()
    assert len(results) == 0


def test_suspended_project_not_rescheduled(pg_pool):
    responses = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Should not appear.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("suspended novel")
    orch.confirm_project(pid)
    ProjectRepository().update_status(pid, "suspended")
    results = orch.run_scheduled_projects()
    assert len(results) == 0
    assert ChapterRepository().get(pid, 1) is None


def test_scheduled_run_does_not_commit_when_project_is_suspended(pg_pool):
    single_round = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Bad prose.',
        '{"verdict": "Reject", "scores": {"logic_consistency": 5, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
    ]
    responses = ["{}"] * 4 + single_round * 3
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("scheduled suspend")
    orch.confirm_project(pid)

    with patch.object(orch, "final_commit") as mock_commit:
        result = orch.run_single_cycle()
        assert result["status"] == "suspended"
        mock_commit.assert_not_called()

    assert ChapterRepository().get(pid, 1) is None
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.status == "suspended"


def test_run_chapter_recovers_from_bounded_revise_loops(pg_pool):
    init_responses = ["{}"] * 4
    loop_unit = [
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Prose.',
        '{"verdict": "Revise", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}, "revision_notes": "revise"}',
    ]
    n9_pass = '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}'
    attempt_1 = ['{"branch_type": "conservative"}'] + loop_unit * 3
    attempt_2 = [
        '{"branch_type": "conservative"}',
        loop_unit[0], loop_unit[1], loop_unit[2], 'Better prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        n9_pass,
        '{"cover_image_prompt": "test"}',
    ]
    responses = init_responses + attempt_1 + attempt_2
    llm = FakeLLM(responses)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("revise loop test")
    orch.confirm_project(pid)
    result = orch.run_chapter_for_project(pid, 1)
    assert result["n7_prose"] == "Better prose."
    assert result["revise_loop_count"] == 0
    assert llm.i == len(responses)
    manifest = ProjectRepository().get(pid)
    assert manifest is not None and manifest.status == "serializing"
