"""Timeline and POV rows keep one AMS document schema in PostgreSQL."""
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.pov_registry import POVRegistry
from ai_novel.memory.timeline_engine import TimelineEngine
from ai_novel.models import AMSDocument
from tests._pg_helpers import create_project


def test_init_shaped_timeline_and_pov_keep_payload(pg_pool):
    create_project("p_ams")
    l2 = L2Store("p_ams")
    l2.write(AMSDocument(
        agent_id="timeline-engine",
        module_name="Timeline_Engine",
        module_type="L2_GLOBAL_STATE",
        updated_by="init-phase",
        payload={
            "calendar": {
                "era_name": "开元",
                "current_date": "开元 元年",
                "epoch_start": "CH_001",
                "elapsed_absolute": "0年",
            },
            "events": [],
            "time_jumps": [],
            "flashback_registry": [],
        },
    ))
    l2.write(AMSDocument(
        agent_id="pov-registry",
        module_name="POV_Registry",
        module_type="L2_GLOBAL_STATE",
        updated_by="init-phase",
        payload={
            "pov_characters": [{"char_id": "PROTAG", "introduced_pov": "CH_001"}],
            "chapter_assignments": [],
            "balance_rules": {"protagonist_min_ratio": 0.25},
            "cross_pov_consistency": [],
        },
    ))

    TimelineEngine("p_ams").add_event("CH_002", description="城门遇袭")
    POVRegistry("p_ams").assign_chapter("CH_002", "PROTAG")

    timeline = l2.read_payload("Timeline_Engine")
    pov = l2.read_payload("POV_Registry")
    assert timeline["calendar"]["era_name"] == "开元"
    assert any(event.get("description") == "城门遇袭" for event in timeline["events"])
    assert any(character.get("char_id") == "PROTAG" for character in pov["pov_characters"])
    assert any(assignment.get("chapter") == "CH_002" for assignment in pov["chapter_assignments"])

    # Archive saves from a fresh instance. The AMS shell must still survive.
    reloaded = TimelineEngine("p_ams").load()
    reloaded["events"] = [event for event in reloaded["events"] if event.get("description") == "城门遇袭"]
    reloaded["events"].append({"event_id": "EVT_009", "chapter": "CH_009", "description": "归档前再记一笔"})
    TimelineEngine("p_ams").save(reloaded)
    archived = l2.read_payload("Timeline_Engine")
    assert archived["calendar"]["era_name"] == "开元"
    assert any(event.get("description") == "归档前再记一笔" for event in archived["events"])
    assert any(event.get("description") == "城门遇袭" for event in archived["events"])


def test_bare_timeline_dict_still_loads(pg_pool):
    create_project("p_bare")
    with pg_pool.transaction() as conn:
        conn.execute(
            """
            INSERT INTO l2_documents (project_id, module_name, agent_id, module_type, updated_by, payload)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            """,
            (
                "p_bare",
                "Timeline_Engine",
                "timeline-engine",
                "L2_GLOBAL_STATE",
                "test",
                '{"calendar": {"era_name": "旧历"}, "events": [{"event_id": "EVT_001", "chapter": "CH_001"}]}',
            ),
        )

    loaded = TimelineEngine("p_bare").load()
    assert loaded["calendar"]["era_name"] == "旧历"
    assert loaded["events"][0]["event_id"] == "EVT_001"
