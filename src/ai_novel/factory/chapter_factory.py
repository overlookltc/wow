from typing import Any
from langgraph.graph import StateGraph, START, END
from ai_novel.models import ChapterState
from ai_novel.agents.nodes import (
    make_n4_narrative, make_n5_plot, make_n3_character,
    make_n6_dialog, make_n7_editor, make_n8_beta, make_n9_critic,
    make_n10_cover, character_veto, veto_reason,
)
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder
from langgraph.checkpoint.memory import MemorySaver


LLMType = Any
# Loops back to N5 allowed within one attempt (reset on every attempt). N8/N9
# Revise verdicts and N3 character vetoes share this budget.
MAX_REVISE_LOOPS = 2
# N9 counts as failing if this many dimensions score below 6, even on "Pass".
N9_LOW_SCORE_LIMIT = 3


def _review_unavailable(report: dict[str, Any]) -> bool:
    return bool(report.get("review_unavailable"))


def _wants_revision(report: dict[str, Any], verdict_key: str) -> bool:
    return report.get(verdict_key) == "Revise" and not _review_unavailable(report)


def _scores_below_thresholds(report: dict[str, Any], thresholds: dict[str, Any] | None) -> list[str]:
    if not thresholds:
        return []
    scores = report.get("scores") or {}
    misses = []
    for key, value in scores.items():
        minimum = thresholds.get(f"{key}_min")
        if (
            isinstance(minimum, (int, float)) and not isinstance(minimum, bool)
            and isinstance(value, (int, float)) and not isinstance(value, bool)
            and value < minimum
        ):
            misses.append(f"{key}={value}")
    return misses


def _low_score_count(report: dict[str, Any]) -> int:
    scores = report.get("scores") or {}
    return sum(
        1 for value in scores.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 6
    )


def build_chapter_factory(llm: LLMType, l2_store: L2Store, l1_buffer: L1Buffer, l3_builder: L3Builder):
    builder = StateGraph(ChapterState)

    n4 = make_n4_narrative(llm, l2_store, l1_buffer, l3_builder)
    n5 = make_n5_plot(llm, l2_store, l1_buffer, l3_builder)
    n3_raw = make_n3_character(llm, l2_store, l1_buffer, l3_builder)
    n6 = make_n6_dialog(llm, l2_store, l1_buffer, l3_builder)
    n7 = make_n7_editor(llm, l2_store, l1_buffer, l3_builder)
    n8_raw = make_n8_beta(llm, l2_store, l1_buffer, l3_builder)
    n9_raw = make_n9_critic(llm, l2_store, l1_buffer, l3_builder)
    n10 = make_n10_cover(llm, l2_store, l1_buffer, l3_builder)

    def n3(state: ChapterState) -> dict[str, Any]:
        result = n3_raw(state)
        audit = result.get("n3_character_audit", {})
        if character_veto(audit):
            result["revise_loop_count"] = state.revise_loop_count + 1
            result["revise_notes"] = state.revise_notes + [f"CharacterVeto: {veto_reason(audit)}"]
        return result

    def n8(state: ChapterState) -> dict[str, Any]:
        result = n8_raw(state)
        report = result.get("n8_beta_report", {})
        if report.get("verdict") == "Reject":
            result["reject_count"] = state.reject_count + 1
        elif _wants_revision(report, "verdict"):
            result["revise_loop_count"] = state.revise_loop_count + 1
        elif report.get("verdict") == "Pass":
            below = _scores_below_thresholds(report, l2_store.read_payload("QA_Thresholds"))
            if below:
                result["revise_notes"] = state.revise_notes + [
                    f"BetaReader: 低于阈值: {', '.join(below)}"
                ]
                result["revise_loop_count"] = state.revise_loop_count + 1
        return result

    def n9(state: ChapterState) -> dict[str, Any]:
        result = n9_raw(state)
        report = result.get("n9_critic_report", {})
        if report.get("overall_verdict") == "Reject":
            result["reject_count"] = state.reject_count + 1
        elif _wants_revision(report, "overall_verdict"):
            result["revise_loop_count"] = state.revise_loop_count + 1
        return result

    builder.add_node("n4", n4)
    builder.add_node("n5", n5)
    builder.add_node("n3", n3)
    builder.add_node("n6", n6)
    builder.add_node("n7", n7)
    builder.add_node("n8", n8)
    builder.add_node("n9", n9)
    builder.add_node("n10", n10)

    builder.add_edge(START, "n4")
    builder.add_edge("n4", "n5")
    builder.add_edge("n5", "n3")

    # N3 veto: the beats go back to N5 with the veto as a revision note while the
    # loop budget lasts; once it is spent the attempt ends (orchestrator retries).
    def route_n3(state: ChapterState) -> str:
        if not character_veto(state.n3_character_audit):
            return "n6"
        if state.revise_loop_count <= MAX_REVISE_LOOPS:
            return "n5"
        return "end"

    builder.add_conditional_edges("n3", route_n3, {"n5": "n5", "n6": "n6", "end": END})
    builder.add_edge("n6", "n7")
    builder.add_edge("n7", "n8")

    # Routing: Pass moves on; a Revise within budget loops back to N5; anything
    # else (Reject, Revise budget exhausted, review unavailable) ends the attempt
    # immediately — later nodes' output would be discarded by the orchestrator.
    def route_n8(state: ChapterState) -> str:
        report = state.n8_beta_report
        if report.get("verdict") == "Pass":
            below = _scores_below_thresholds(report, l2_store.read_payload("QA_Thresholds"))
            if below and state.revise_loop_count <= MAX_REVISE_LOOPS:
                return "n5"
            return "n9"
        if _wants_revision(report, "verdict") and state.revise_loop_count <= MAX_REVISE_LOOPS:
            return "n5"
        return "end"

    builder.add_conditional_edges("n8", route_n8, {"n5": "n5", "n9": "n9", "end": END})

    def route_n9(state: ChapterState) -> str:
        report = state.n9_critic_report
        if report.get("overall_verdict") == "Pass":
            if _low_score_count(report) >= N9_LOW_SCORE_LIMIT:
                return "end"
            return "n10"
        if _wants_revision(report, "overall_verdict") and state.revise_loop_count <= MAX_REVISE_LOOPS:
            return "n5"
        return "end"

    builder.add_conditional_edges("n9", route_n9, {"n5": "n5", "n10": "n10", "end": END})
    builder.add_edge("n10", END)

    return builder.compile(checkpointer=MemorySaver())
