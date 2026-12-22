import logging
from typing import Any, Sequence
from langgraph.graph import StateGraph, START, END
from ai_novel.models import ChapterState
from ai_novel.agents.nodes import (
    make_n4_narrative, make_n5_plot, make_n3_character,
    make_n6_dialog, make_n7_editor, make_n8_beta, make_n9_critic,
    make_n10_cover, make_self_check, character_veto, veto_reason,
)
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.factory.language_check import MAX_FOREIGN_CHARS, count_foreign, foreign_passages
from ai_novel.factory.quality_gate import (
    N9_LOW_SCORE_LIMIT,
    has_invalid_scores as _has_invalid_scores,
    low_score_count as _low_score_count,
    review_unavailable as _review_unavailable,
    revision_scope as _revision_scope,
    scores_below_thresholds as _scores_below_thresholds,
    wants_revision as _wants_revision,
)
from langgraph.checkpoint.memory import MemorySaver


logger = logging.getLogger(__name__)

LLMType = Any
# Loops back to N5 or N7 allowed within one attempt (reset on every attempt). N8/N9
# Revise verdicts and N3 character vetoes share this budget.
MAX_REVISE_LOOPS = 2
# One more loop when only the text needs edits, so small slips do not discard a chapter.
EXTRA_PROSE_LOOPS = 1


def build_chapter_factory(
    llm: LLMType, l2_store: L2Store, l1_buffer: L1Buffer, l3_builder: L3Builder, recent_chapters: Sequence[str] = ()
):
    """Build the graph for one chapter. ``recent_chapters`` holds the text of the last ones, oldest first."""
    builder = StateGraph(ChapterState)

    n4 = make_n4_narrative(llm, l2_store, l1_buffer, l3_builder)
    n5 = make_n5_plot(llm, l2_store, l1_buffer, l3_builder)
    n3_raw = make_n3_character(llm, l2_store, l1_buffer, l3_builder)
    n6 = make_n6_dialog(llm, l2_store, l1_buffer, l3_builder, recent_chapters)
    n7 = make_n7_editor(llm, l2_store, l1_buffer, l3_builder, recent_chapters)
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

    def next_scope(state: ChapterState, report: dict[str, Any]) -> str:
        # Editing the text cannot replace beats, a character check, or dialogue that fell back to
        # defaults, and a chapter with a fallback is never published.
        return "plan" if {"N3", "N5", "N6"} & state.fallbacks.keys() else _revision_scope(report)

    def n8(state: ChapterState) -> dict[str, Any]:
        result = n8_raw(state)
        report = result.get("n8_beta_report", {})
        if report.get("verdict") == "Reject":
            result["reject_count"] = state.reject_count + 1
        elif _wants_revision(report, "verdict"):
            result["revise_loop_count"] = state.revise_loop_count + 1
            result["revise_scope"] = next_scope(state, report)
        elif report.get("verdict") == "Pass":
            below = _scores_below_thresholds(report, l2_store.read_payload("QA_Thresholds"))
            if below:
                notes = f"BetaReader: below threshold: {', '.join(below)}"
                if report.get("revision_notes"):
                    notes += f"; {report['revision_notes']}"
                result["revise_notes"] = state.revise_notes + [notes]
                result["revise_loop_count"] = state.revise_loop_count + 1
                result["revise_scope"] = next_scope(state, report)
        return result

    def n9(state: ChapterState) -> dict[str, Any]:
        result = n9_raw(state)
        report = result.get("n9_critic_report", {})
        if report.get("overall_verdict") == "Reject":
            result["reject_count"] = state.reject_count + 1
        elif _wants_revision(report, "overall_verdict"):
            result["revise_loop_count"] = state.revise_loop_count + 1
            result["revise_scope"] = next_scope(state, report)
        return result

    def check_language(state: ChapterState) -> dict[str, Any]:
        """Send a draft that is not all in English back to the writer, once per draft.

        This has its own allowance, so it leaves the reviewers' revisions alone.
        """
        updates: dict[str, Any] = {"language_retry": False}
        beat = state.n5_beat_sheet
        if beat is not None and count_foreign(beat.chapter_title):
            logger.warning("Chapter %s: the planned title is not in English; using the writer's", state.chapter_seq)
            updates["n5_beat_sheet"] = beat.model_copy(update={"chapter_title": ""})
        record = state.chapter_summary.model_dump() if state.chapter_summary else None
        passages = foreign_passages([state.n7_prose, record])
        if not passages:
            return updates
        logger.warning("Chapter %s is not all in English%s: %s", state.chapter_seq,
                       " after a revision" if state.language_retry else "", passages)
        if not state.language_retry:
            note = (
                "Language: the chapter and its record must be in English. Put these passages, and any others "
                f"like them, into natural American English: {'; '.join(passages)}"
            )
            return {**updates, "language_retry": True, "revise_scope": "prose", "revise_notes": state.revise_notes + [note]}
        if count_foreign(record) > MAX_FOREIGN_CHARS:
            updates["chapter_summary"] = None  # rebuilt from the beats
        return updates

    builder.add_node("n4", n4)
    builder.add_node("n5", n5)
    builder.add_node("n3", n3)
    builder.add_node("n6", n6)
    builder.add_node("n7", n7)
    builder.add_node("self_check", make_self_check(llm, l2_store, recent_chapters))
    builder.add_node("check_language", check_language)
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
    builder.add_edge("n7", "self_check")
    builder.add_edge("self_check", "check_language")

    # A draft that is still not in English is not worth a review; the orchestrator retries.
    def route_language(state: ChapterState) -> str:
        if state.language_retry:
            return "n7"
        return "end" if count_foreign(state.n7_prose) > MAX_FOREIGN_CHARS else "n8"

    builder.add_conditional_edges("check_language", route_language, {"n7": "n7", "n8": "n8", "end": END})

    # Routing: Pass moves on; a Revise within budget loops back to N7 when edits to the
    # draft are enough, or to N5 when the events must change; anything
    # else (Reject, Revise budget exhausted, review unavailable) ends the attempt
    # immediately — later nodes' output would be discarded by the orchestrator.
    def loop_target(state: ChapterState) -> str:
        prose_only = state.revise_scope == "prose"
        if state.revise_loop_count > MAX_REVISE_LOOPS + (EXTRA_PROSE_LOOPS if prose_only else 0):
            return "end"
        return "n7" if prose_only else "n5"

    def route_n8(state: ChapterState) -> str:
        report = state.n8_beta_report
        if report.get("verdict") == "Pass":
            below = _scores_below_thresholds(report, l2_store.read_payload("QA_Thresholds"))
            if below:
                return loop_target(state)
            return "n9"
        if _wants_revision(report, "verdict"):
            return loop_target(state)
        return "end"

    builder.add_conditional_edges("n8", route_n8, {"n5": "n5", "n7": "n7", "n9": "n9", "end": END})

    def route_n9(state: ChapterState) -> str:
        report = state.n9_critic_report
        if report.get("overall_verdict") == "Pass":
            if _has_invalid_scores(report) or _low_score_count(report) >= N9_LOW_SCORE_LIMIT:
                return "end"
            return "n10"
        if _wants_revision(report, "overall_verdict"):
            return loop_target(state)
        return "end"

    builder.add_conditional_edges("n9", route_n9, {"n5": "n5", "n7": "n7", "n10": "n10", "end": END})
    builder.add_edge("n10", END)

    return builder.compile(checkpointer=MemorySaver())
