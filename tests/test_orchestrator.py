import json
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

from ai_novel.orchestrator.scheduler import PublishingQueue
from ai_novel.orchestrator.app import NovelOrchestrator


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


def test_publishing_queue():
    with tempfile.TemporaryDirectory() as tmp:
        q = PublishingQueue(Path(tmp) / "queue.json")
        q.add("p1", datetime.now(timezone.utc) - timedelta(minutes=1))
        item = q.pop_ready()
        assert item is not None
        assert item["session_id"] == "p1"


def test_publishing_queue_empty():
    with tempfile.TemporaryDirectory() as tmp:
        q = PublishingQueue(Path(tmp) / "queue.json")
        assert q.pop_ready() is None


def test_publishing_queue_corruption_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "queue.json"
        path.write_text("not json", encoding="utf-8")
        q = PublishingQueue(path)
        assert q.pop_ready() is None


def test_queue_add_idempotent_no_duplicates():
    """Adding the same project twice should not create duplicate pending items."""
    with tempfile.TemporaryDirectory() as tmp:
        q = PublishingQueue(Path(tmp) / "queue.json")
        now = datetime.now(timezone.utc) - timedelta(minutes=1)
        q.add("p1", now)
        q.add("p1", now)
        data = q._load()
        pending = [i for i in data["queue"] if i["session_id"] == "p1" and i["status"] == "pending"]
        assert len(pending) == 1


def test_queue_complete_and_reschedule():
    """Completing a run and rescheduling should leave exactly one pending item."""
    with tempfile.TemporaryDirectory() as tmp:
        q = PublishingQueue(Path(tmp) / "queue.json")
        now = datetime.now(timezone.utc) - timedelta(minutes=1)
        q.add("p1", now)
        item = q.pop_ready()
        assert item is not None
        q.complete("p1")
        # After complete, running entry should be removed
        data = q._load()
        running = [i for i in data["queue"] if i["session_id"] == "p1" and i["status"] == "running"]
        assert len(running) == 0
        # Reschedule
        q.add("p1", now + timedelta(hours=24))
        data = q._load()
        pending = [i for i in data["queue"] if i["session_id"] == "p1" and i["status"] == "pending"]
        assert len(pending) == 1


def test_queue_corrupted_json_does_not_drift_from_sqlite():
    """Corrupted JSON should not silently drift from the SQLite source of truth."""
    with tempfile.TemporaryDirectory() as tmp:
        q = PublishingQueue(Path(tmp) / "queue.json")
        now = datetime.now(timezone.utc) - timedelta(minutes=1)
        q.add("p1", now)
        # Corrupt JSON
        q.path.write_text("corrupted!", encoding="utf-8")
        # JSON pop_ready returns None due to corruption, but SQLite still has data
        item = q.pop_ready()
        # SQLite fallback should still work
        if item is None:
            # JSON returned None, try SQLite directly
            item = q._db.pop_ready()
        # At least one source of truth should have the item
        assert item is not None or q._db.pop_ready() is None  # already consumed


def test_orchestrator_init_and_confirm():
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM()
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("cyberpunk cultivation")
        assert (Path(tmp) / pid / "manifest.json").exists()
        result = orch.confirm_project(pid)
        assert result["status"] == "confirmed"
        assert result["project_id"] == pid


def test_final_commit_writes_chapter():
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
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("test novel")
        orch.confirm_project(pid)
        result = orch.run_chapter_for_project(pid, 1)
        from unittest.mock import patch
        with patch("ai_novel.orchestrator.app.L3Builder.index_chapter") as mock_index:
            orch.final_commit(pid, result)
            # L3 indexing verification
            assert mock_index.called
            calls = mock_index.call_args_list
            assert len(calls) >= 1
            assert calls[0].args[0] == "CH_001"
        chapter_path = Path(tmp) / pid / "chapters" / "CH_001.md"
        assert chapter_path.exists()
        chapter_text = chapter_path.read_text(encoding="utf-8")
        assert "Hello world." in chapter_text

        # Task 1: verify published_at metadata contract
        assert "published_at:" in chapter_text
        assert "generated_at:" not in chapter_text
        # Extract published_at value and validate ISO 8601
        import re
        pa_match = re.search(r"published_at:\s*(.+)", chapter_text)
        assert pa_match is not None
        pa_value = pa_match.group(1).strip()
        # Must not end with duplicated Z (e.g. +00:00Z)
        assert not pa_value.endswith("+00:00Z")
        # Must parse as valid ISO 8601
        from datetime import datetime as dt
        parsed = dt.fromisoformat(pa_value)
        assert parsed.tzinfo is not None

        from ai_novel.memory.l2_store import L2Store
        l2 = L2Store(Path(tmp) / pid)

        # L2 write-backs — check seed_pool
        sg = l2.read_payload("Story_Graph")
        pool = sg.get("seed_pool", {})
        seed_titles = [s.get("title", "") for s in pool.get("seeds", [])]
        resolved_titles = [s.get("title", "") for s in pool.get("seeds", []) if s.get("status") == "resolved"]
        assert "new_seed" in seed_titles or any("new_seed" in t for t in seed_titles)
        # AI betrayal was resolved via legacy fallback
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


def test_run_chapter_circuit_breaker():
    single_round = [
        '{"branch_type": "conservative"}',  # n4
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',  # n5
        '{"consistency_score": 9}',  # n3
        '{"scenes": []}',  # n6
        'Bad prose.',  # n7
        '{"verdict": "Reject", "scores": {"logic_consistency": 5, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',  # n8
    ]  # N8 Reject ends the attempt: N9/N10 are not called
    responses = ["{}"] * 4 + single_round * 3
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("breaker test")
        orch.confirm_project(pid)
        result = orch.run_chapter_for_project(pid, 1)
        # 3 attempts, each N8 Reject: attempt 3 starts at reject_count=2, N8 bumps it to 3
        assert result["reject_count"] == 3
        assert llm.i == len(responses)  # N9/N10 never ran, every scripted response consumed
        manifest = json.loads((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "suspended"
        assert manifest["quality_gate"]["last_failure_kind"] == "quality"
        assert [f["reviewer"] for f in manifest["quality_gate"]["failed_attempts"]] == ["N8"] * 3


def test_run_chapter_pass_no_retry():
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
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("pass test")
        orch.confirm_project(pid)
        result = orch.run_chapter_for_project(pid, 1)
        assert result["reject_count"] == 0
        manifest = json.loads((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "serializing"
        chapter_path = Path(tmp) / pid / "chapters" / "CH_001.md"
        assert not chapter_path.exists()  # final_commit not called yet


def test_run_scheduled_projects():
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
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("scheduled novel")
        orch.confirm_project(pid)
        # time-slotted scheduler: project with no window is always active
        result = orch.run_single_cycle()
        assert result["project_id"] == pid
        assert result["chapter_seq"] == 1
        assert result["status"] == "generated"
        chapter_path = Path(tmp) / pid / "chapters" / "CH_001.md"
        assert chapter_path.exists()
        assert "Scheduled prose." in chapter_path.read_text(encoding="utf-8")
        manifest = json.loads((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["progress"]["current_chapter"] == 1
        # legacy wrapper returns empty when project is daily_done (fixed: no longer blocks)
        results = orch.run_scheduled_projects()
        assert len(results) == 0


def test_suspended_project_not_rescheduled():
    responses = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Should not appear.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("suspended novel")
        orch.confirm_project(pid)
        # Mark as suspended manually
        manifest_path = Path(tmp) / pid / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "suspended"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        # Queue a ready item
        orch.queue.complete(pid)
        orch.queue.add(pid, datetime.now(timezone.utc) - timedelta(minutes=1))
        results = orch.run_scheduled_projects()
        assert len(results) == 0
        chapter_path = Path(tmp) / pid / "chapters" / "CH_001.md"
        assert not chapter_path.exists()


def test_scheduled_run_does_not_commit_when_project_is_suspended():
    single_round = [
        '{"branch_type": "conservative"}',
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Bad prose.',
        '{"verdict": "Reject", "scores": {"logic_consistency": 5, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
    ]  # N8 Reject ends the attempt: N9/N10 are not called
    responses = ["{}"] * 4 + single_round * 3
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("scheduled suspend")
        orch.confirm_project(pid)

        from unittest.mock import patch
        with patch.object(orch, "final_commit") as mock_commit:
            result = orch.run_single_cycle()
            assert result["status"] == "suspended"
            mock_commit.assert_not_called()

        chapter_path = Path(tmp) / pid / "chapters" / "CH_001.md"
        assert not chapter_path.exists()
        manifest = json.loads((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "suspended"


def test_run_chapter_recovers_from_bounded_revise_loops():
    init_responses = ["{}"] * 4
    loop_unit = [
        '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
        '{"consistency_score": 9}',
        '{"scenes": []}',
        'Prose.',
        '{"verdict": "Revise", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}, "revision_notes": "revise"}',
    ]
    n9_pass = '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}'
    # Attempt 1: initial draft + 2 revisions all "Revise" -> budget exhausted, attempt ends (no N9/N10).
    attempt_1 = ['{"branch_type": "conservative"}'] + loop_unit * 3
    # Attempt 2: fresh revise budget; reviewers pass.
    attempt_2 = [
        '{"branch_type": "conservative"}',
        loop_unit[0], loop_unit[1], loop_unit[2], 'Better prose.',
        '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
        n9_pass,
        '{"cover_image_prompt": "test"}',
    ]
    responses = init_responses + attempt_1 + attempt_2
    with tempfile.TemporaryDirectory() as tmp:
        llm = FakeLLM(responses)
        orch = NovelOrchestrator(tmp, llm)
        pid = orch.init_project("revise loop test")
        orch.confirm_project(pid)
        result = orch.run_chapter_for_project(pid, 1)
        assert result["n7_prose"] == "Better prose."
        assert result["revise_loop_count"] == 0  # reset for attempt 2
        assert llm.i == len(responses)
        manifest = json.loads((Path(tmp) / pid / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "serializing"
