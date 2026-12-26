import json
import logging
import re
from typing import Any, Callable, Sequence

from ai_novel.agents.prompts import get_prompt
from ai_novel.agents.self_check import correct_chapter
from ai_novel.agents.summary_parser import coerce_chapter_summary, split_record
from ai_novel.factory.quality_gate import open_alert, review_alerts
from ai_novel.memory.context_assembly import assemble_context
from ai_novel.memory.earlier_text import EarlierText
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.lie_ledger import lies_for_planners, lies_for_writers
from ai_novel.memory.repeated_phrases import negated_actions, pet_words, repeated_lines, repeated_phrases, worn_phrases
from ai_novel.memory.seed_manager import locate_volume
from ai_novel.models import BeatSheet, ChapterState, ChapterSummary
from ai_novel.utils import extract_json, strip_unstorable_chars

logger = logging.getLogger(__name__)

LLMType = Callable[[str], str]

VALID_VERDICTS = ("Pass", "Revise", "Reject")
# Readers decide in these chapters whether to stay, so the premise must show here.
OPENING_CHAPTERS = 3
_GENRE_PROMISE_KEYS = ("genre", "sub_genre", "reader_promise", "pacing_notes")
_BETA_NOTE_PREFIX = "BetaReader: "


def _normalize_verdict(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    for v in VALID_VERDICTS:
        if value.strip().lower() == v.lower():
            return v
    return None


def _parse_review(raw: str) -> dict[str, Any] | None:
    data = extract_json(raw)
    return data if isinstance(data, dict) else None


# When a reply is broken, extract_json returns the first inner object that still parses. A real
# reply has at least one of these top-level keys; a fragment has none and must not stand in for it.
# N10 is not listed: an odd cover prompt is no reason to discard a finished chapter.
_REPLY_KEYS = {
    "N3": ("veto_power_exercised", "consistency_score", "vetoed_beats", "character_states"),
    "N4": ("selected_path", "branch_type", "path_previews", "pov_decision", "held_back"),
    "N6": ("scenes",),
    "N7 [SUMMARY_JSON]": ("summary_200", "summary", "key_events", "state_changes", "title"),
}


def _parse_node_output(raw: str, node: str, chapter_seq: int) -> dict[str, Any] | None:
    """Parse a non-gate node's JSON output; log and return None when unusable."""
    data = extract_json(raw or "")
    keys = _REPLY_KEYS.get(node)
    if not isinstance(data, dict) or (keys and not any(key in data for key in keys)):
        logger.warning("%s output unparseable for chapter %s; using defaults", node, chapter_seq)
        return None
    return data


def _mark_fallback(state: ChapterState, node: str, reason: str | None) -> dict[str, str]:
    """Return the updated fallbacks map: set this node's reason, or clear it on success."""
    fallbacks = {k: v for k, v in state.fallbacks.items() if k != node}
    if reason:
        fallbacks[node] = reason
    return fallbacks


def character_veto(audit: dict[str, Any]) -> bool:
    """True when N3 vetoed beats: the explicit flag, or any listed vetoed_beats."""
    if not isinstance(audit, dict):
        return False
    flag = audit.get("veto_power_exercised")
    if isinstance(flag, str):
        flag = flag.strip().lower() in ("true", "yes", "1")
    beats = audit.get("vetoed_beats")
    return flag is True or bool(isinstance(beats, list) and beats)


def veto_reason(audit: dict[str, Any], limit: int = 600) -> str:
    """One-line summary of an N3 veto, used as a revision note for N5."""
    if not isinstance(audit, dict):
        audit = {}
    parts: list[str] = []
    vetoed_beats = audit.get("vetoed_beats")
    if isinstance(vetoed_beats, list):
        for beat in vetoed_beats:
            parts.append(json.dumps(beat, ensure_ascii=False) if isinstance(beat, (dict, list)) else str(beat))
    for key in ("corrected_beat", "fix_suggestion"):
        value = audit.get(key)
        if value:
            text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            parts.append(f"{key}: {text}")
    reason = "; ".join(parts) or "a character acts against their profile (no beat was named)"
    return reason[:limit]


def _chapter_brief(state: ChapterState, l2_store: L2Store) -> dict[str, Any]:
    """The N4 decisions the writing and review nodes need: number, POV, flashback, ending.

    N4's full output only reaches N5, and the beat sheet has no field for the POV.
    """
    decision = state.n4_narrative_decision if isinstance(state.n4_narrative_decision, dict) else {}
    pov = decision.get("pov_decision")
    if not isinstance(pov, dict):
        pov = {}
    char_id = pov.get("selected_pov")
    if not isinstance(char_id, str) or not char_id.strip():
        char_id = "PROTAG"
    distance = pov.get("narrative_distance")
    brief: dict[str, Any] = {
        "chapter_number": state.chapter_seq,
        "pov": {
            "id": char_id,
            "name": _character_name(l2_store, char_id),
            "narrative_distance": distance if isinstance(distance, str) and distance.strip() else "close",
        },
        "ending_type": decision.get("cliffhanger_type") or "",
        "ending": decision.get("cliffhanger_precision") or "",
    }
    flashback = _flashback_annotation(decision)
    if flashback:
        brief["flashback"] = flashback
    return brief


def _volume_position(l2_store: L2Store, chapter_seq: int) -> dict[str, Any]:
    """Where the chapter falls in the volume plan, so reveals can be kept to their schedule."""
    volumes = l2_store.read_payload("Story_Graph").get("volume_structure")
    volumes = [v for v in volumes if isinstance(v, dict)] if isinstance(volumes, list) else []
    try:
        volume, chapter = locate_volume(volumes, chapter_seq)
    except (TypeError, ValueError):
        logger.warning("volume plan is malformed; chapter %s has no volume position", chapter_seq)
        return {}
    position: dict[str, Any] = {"volume": volume, "chapter_in_volume": chapter}
    planned = next((v.get("chapters") for v in volumes if v.get("volume") == volume), None)
    if planned:
        position["chapters_in_volume"] = planned
    return position


def _genre_promise(l2_store: L2Store) -> dict[str, dict[str, str]]:
    """What fans of this genre came for, passed to the planner and beta reader in every chapter."""
    genre = l2_store.read_payload("Genre_Engine")
    promise = {
        key: genre[key]
        for key in _GENRE_PROMISE_KEYS
        if isinstance(genre.get(key), str) and genre[key].strip()
    }
    return {"genre_promise": promise} if promise else {}


def _book_hook(l2_store: L2Store, chapter_seq: int) -> dict[str, dict[str, str]]:
    """The book's premise, for the opening chapters that have to put it on the page."""
    if chapter_seq > OPENING_CHAPTERS:
        return {}
    genre = l2_store.read_payload("Genre_Engine")
    hook = {key: genre[key] for key in ("logline",) if isinstance(genre.get(key), str) and genre[key].strip()}
    return {"book_hook": hook} if hook else {}


def _lies(l2_store: L2Store, chapter_seq: int, *, writer: bool = False) -> dict[str, Any]:
    """This chapter's planned lies, without the truth for agents whose words reach the page."""
    planned = lies_for_planners(l2_store.read_payload("Story_Graph").get("lie_ledger"), chapter_seq)
    if not planned:
        return {}
    return {"lies": lies_for_writers(planned) if writer else planned}


def _held_back(state: ChapterState) -> list[Any]:
    """Turns N4 says belong to later chapters."""
    decision = state.n4_narrative_decision if isinstance(state.n4_narrative_decision, dict) else {}
    held_back = decision.get("held_back")
    return held_back if isinstance(held_back, list) else []


def _earlier_beta_notes(state: ChapterState) -> dict[str, list[str]]:
    """Notes N8 itself wrote on earlier drafts of this chapter."""
    notes = [
        note[len(_BETA_NOTE_PREFIX):].strip()
        for note in state.revise_notes
        if isinstance(note, str) and note.startswith(_BETA_NOTE_PREFIX)
    ]
    notes = [note for note in notes if note]
    return {"earlier_notes": notes} if notes else {}


def _character_name(l2_store: L2Store, char_id: str) -> str:
    nodes = l2_store.read_payload("Character_Graph").get("nodes")
    for node in nodes if isinstance(nodes, list) else []:
        if isinstance(node, dict) and node.get("char_id") == char_id and node.get("name"):
            return str(node["name"])
    if char_id == "PROTAG":
        protagonist = l2_store.read_payload("Psycho_Matrix").get("protagonist")
        if isinstance(protagonist, dict) and protagonist.get("name"):
            return str(protagonist["name"])
    return char_id


def _chapter_id(value: Any) -> str:
    """The stored id for "CH_001", "Chapter 1", or 1; empty when no chapter is named."""
    number = re.search(r"(\d{1,6})\s*$", str(value)) if isinstance(value, (str, int)) and not isinstance(value, bool) else None
    return f"CH_{int(number.group(1)):03d}" if number else ""


def _flashback_annotation(decision: dict[str, Any]) -> dict[str, Any] | None:
    """N4's flashback annotation when a flashback is enabled, else None."""
    pov = decision.get("pov_decision")
    if not isinstance(pov, dict):
        pov = {}
    annotation = pov.get("flashback_annotation") or decision.get("flashback_annotation")
    if not isinstance(annotation, dict):
        annotation = {}
    flag = pov.get("flashback_enabled") or decision.get("flashback_enabled")
    if isinstance(flag, str):
        flag = flag.strip().lower() in ("true", "yes", "1")
    return annotation if annotation.get("enabled") or flag is True else None


def _run_review(llm: LLMType, ctx: str, verdict_key: str, reviewer: str) -> dict[str, Any]:
    """Run a QA reviewer (N8/N9) and fail closed.

    An unparseable report, or one without a valid verdict, gets one retry.
    If it is still unusable the verdict becomes "Revise" — never "Pass" — so a
    chapter can't be published without an actual review.
    """
    for _ in range(2):
        report = _parse_review(llm(ctx))
        if report is not None:
            verdict = _normalize_verdict(report.get(verdict_key))
            scores = report.get("scores")
            if scores is not None and not isinstance(scores, dict):
                continue
            if verdict is not None:
                report[verdict_key] = verdict
                if scores is None:
                    report["scores"] = {}
                return report
    logger.warning("%s returned no usable verdict after retry; failing closed with Revise", reviewer)
    return {
        verdict_key: "Revise",
        "review_unavailable": True,
        "scores": {},
    }


def make_n4_narrative(
    llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any, earlier_chapters: EarlierText = EarlierText()
):
    def n4(state: ChapterState) -> dict[str, Any]:
        # Reader votes injected by the orchestrator before the graph runs.
        n4_state = state.n4_narrative_decision if isinstance(state.n4_narrative_decision, dict) else {}
        reader_context = n4_state.get("reader_context")
        if not isinstance(reader_context, dict):
            reader_context = {}
        ctx = assemble_context(
            "narrative-designer",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input={
                "chapter_seq": state.chapter_seq,
                "volume_position": _volume_position(l2_store, state.chapter_seq),
                **_genre_promise(l2_store),
                **_book_hook(l2_store, state.chapter_seq),
                **_lies(l2_store, state.chapter_seq),
                "revise_notes": state.revise_notes,
                "reader_context": reader_context,
            },
            system_instruction=get_prompt("narrative-designer"),
            earlier_chapters=earlier_chapters,
        )
        parsed = _parse_node_output(llm(ctx), "N4", state.chapter_seq)
        default = {
            "branch_type": "conservative",
            "selected_path": "conservative_path",
            "path_previews": {
                "conservative_path": {"summary": "", "narrative_entropy": 3, "convergence_risk": 2},
                "aggressive_path": {"summary": "", "narrative_entropy": 6, "convergence_risk": 5},
                "chaotic_path": {"summary": "", "narrative_entropy": 9, "convergence_risk": 8},
            },
            "seeds_to_plant": [],
            "seeds_to_resolve": [],
            "mandatory_recovery_command": None,
            "cliffhanger_type": "suspense",
            "cliffhanger_precision": "",
            "decision_matrix": {"logic_fit_score": 7, "emotional_impact_score": 6},
            "reasoning": "default",
        }
        decision = parsed if parsed is not None else default
        if reader_context:
            decision["reader_context"] = reader_context  # keep it for N5 and the commit
        return {"n4_narrative_decision": decision,
                "fallbacks": _mark_fallback(state, "N4", None if parsed is not None else "unparseable output")}

    return n4


def make_n5_plot(
    llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any, earlier_chapters: EarlierText = EarlierText()
):
    def n5(state: ChapterState) -> dict[str, Any]:
        n4_state = state.n4_narrative_decision if isinstance(state.n4_narrative_decision, dict) else {}
        task_input: dict[str, Any] = {
            "n4_decision": n4_state,
            "chapter_seq": state.chapter_seq,
            "volume_position": _volume_position(l2_store, state.chapter_seq),
            **_lies(l2_store, state.chapter_seq),
            "revise_notes": state.revise_notes,
        }
        # The shared notes only say that something came out too early; the planner may know what.
        early_reveal = open_alert(state.n8_beta_report, "early_reveal_alert")
        if early_reveal:
            task_input["early_reveal"] = early_reveal
        if state.n5_beat_sheet is not None and "N5" not in state.fallbacks:
            task_input["previous_beat_sheet"] = state.n5_beat_sheet.model_dump()
        ctx = assemble_context(
            "plot-architect",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input=task_input,
            system_instruction=get_prompt("plot-architect"),
            earlier_chapters=earlier_chapters,
        )
        parsed = _parse_node_output(llm(ctx), "N5", state.chapter_seq)
        default_data = {
            "chapter_id": f"CH_{state.chapter_seq:03d}",
            "structural_role": "setup",
            "five_components": {},
            "atomic_beats": [],
            "scene_id": f"SC_{state.chapter_seq:03d}",
            "narrative_function": "advance_plot",
            "key_beats": [],
            "subtext_instruction": "",
            "mandatory_elements": [],
            "exact_facts": [],
            "causal_chain_validation": "",
            "new_revelations_count": 0,
            "character_assets_used": [],
            "state_deltas": {},
            "estimated_word_count": 2000,
            "has_plot_choice": False,
            "plot_choice_hint": "",
        }
        reason = None
        if parsed is None:
            reason = "unparseable output"
        else:
            try:
                if BeatSheet.is_template_regurgitation(parsed):
                    logger.warning("N5 echoed the prompt template for chapter %s; using default skeleton", state.chapter_seq)
                    reason = "template regurgitation"
                else:
                    beat_sheet = BeatSheet(**parsed)
            except Exception:
                logger.warning("N5 beat sheet invalid for chapter %s; using default skeleton", state.chapter_seq, exc_info=True)
                reason = "invalid beat sheet"
        if reason is not None:
            beat_sheet = BeatSheet(**default_data)
        return {"n5_beat_sheet": beat_sheet, "fallbacks": _mark_fallback(state, "N5", reason)}

    return n5


def make_n3_character(llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any):
    def n3(state: ChapterState) -> dict[str, Any]:
        task_input: dict[str, Any] = {
            "beat_sheet": state.n5_beat_sheet.model_dump() if state.n5_beat_sheet else {},
            **_lies(l2_store, state.chapter_seq, writer=True),
            "revise_notes": state.revise_notes,
        }
        n4_state = state.n4_narrative_decision if isinstance(state.n4_narrative_decision, dict) else {}
        reader_context = n4_state.get("reader_context")
        if not isinstance(reader_context, dict):
            reader_context = {}
        popularity = reader_context.get("character_popularity")
        if popularity is not None:
            task_input["heat_ranking"] = popularity

        # Inject snapshot data if flashback is enabled
        fb_annotation = _flashback_annotation(n4_state)
        if fb_annotation is not None:
            target_chapter = _chapter_id(fb_annotation.get("target_chapter"))
            if target_chapter:
                from ai_novel.memory.timeline_engine import TimelineEngine
                tl_project_id = (
                    getattr(l1_buffer, "project_id", None)
                    or getattr(l2_store, "project_id", None)
                )
                if tl_project_id:
                    tl = TimelineEngine(tl_project_id)
                    snap = tl.get_snapshot(target_chapter)
                    if snap:
                        task_input["snapshot_data"] = snap
                        task_input["flashback_target"] = target_chapter

        ctx = assemble_context(
            "character-psychologist",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input=task_input,
            system_instruction=get_prompt("character-psychologist"),
        )
        parsed = _parse_node_output(llm(ctx), "N3", state.chapter_seq)
        default = {
            "consistency_score": 8,
            "veto_power_exercised": False,
            "vetoed_beats": [],
            "character_states": {},
            "motivation_trace": "",
            "fix_suggestion": "",
        }
        audit = parsed if parsed is not None else default
        return {"n3_character_audit": audit,
                "fallbacks": _mark_fallback(state, "N3", None if parsed is not None else "unparseable output")}
    return n3


def make_n6_dialog(llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any, recent_chapters: Sequence[str] = ()):
    worn = worn_phrases(recent_chapters)

    def n6(state: ChapterState) -> dict[str, Any]:
        ctx = assemble_context(
            "dialog-specialist",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input={
                "beat_sheet": state.n5_beat_sheet.model_dump() if state.n5_beat_sheet else {},
                "chapter_brief": _chapter_brief(state, l2_store),
                **_lies(l2_store, state.chapter_seq, writer=True),
                "audit": state.n3_character_audit,
                "revise_notes": state.revise_notes,
                **({"worn_phrases": worn} if worn else {}),
            },
            system_instruction=get_prompt("dialog-specialist"),
        )
        parsed = _parse_node_output(llm(ctx), "N6", state.chapter_seq)
        default = {
            "scenes": [],
            "voice_validation": {},
            "emotional_residue_for_n3": "",
        }
        dialog = parsed if parsed is not None else default
        return {"n6_dialog_scene": dialog,
                "fallbacks": _mark_fallback(state, "N6", None if parsed is not None else "unparseable output")}
    return n6


def make_n7_editor(llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any, recent_chapters: Sequence[str] = ()):
    worn = worn_phrases(recent_chapters)

    def n7(state: ChapterState) -> dict[str, Any]:
        task_input: dict[str, Any] = {
            "beat_sheet": state.n5_beat_sheet.model_dump() if state.n5_beat_sheet else {},
            "chapter_brief": _chapter_brief(state, l2_store),
            **_lies(l2_store, state.chapter_seq, writer=True),
            "dialog": state.n6_dialog_scene,
            "audit": state.n3_character_audit,
            "revise_notes": state.revise_notes,
        }
        if state.n7_prose.strip():
            task_input["previous_draft"] = state.n7_prose
            task_input["revision_scope"] = state.revise_scope or "plan"
        # Edits to an approved story copy the rest word for word, so there is nothing to steer.
        if worn and state.revise_scope != "prose":
            task_input["worn_phrases"] = worn
        ctx = assemble_context(
            "editor",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input=task_input,
            system_instruction=get_prompt("editor"),
        )
        prose = strip_unstorable_chars(llm(ctx))
        # Edits to the text leave the last record usable if the model omits a new one.
        kept_summary = state.chapter_summary if state.revise_scope == "prose" else None
        prose, record = split_record(prose)
        result: dict[str, Any] = {"n7_prose": prose, "chapter_summary": kept_summary}
        if record:
            summary_data = _parse_node_output(record, "N7 [SUMMARY_JSON]", state.chapter_seq)
            if summary_data:
                summary, dropped = coerce_chapter_summary(summary_data, f"CH_{state.chapter_seq:03d}")
                if dropped:
                    logger.warning("N7 [SUMMARY_JSON] for chapter %s: dropped %d malformed item(s): %s",
                                   state.chapter_seq, len(dropped), ", ".join(dropped))
                result["chapter_summary"] = summary

        return result
    return n7


def _ask_self_check(llm: LLMType, prompt: str) -> str:
    return llm(prompt)


def make_self_check(
    llm: LLMType,
    l2_store: L2Store,
    recent_chapters: Sequence[str] = (),
    earlier_chapters: EarlierText = EarlierText(),
):
    """Let the writer correct slips in a new draft before the Beta Reader sees it.

    Edits to an approved story (scope "prose") are skipped: they are already corrections. A draft
    that was put into English is new text, so it is checked.
    The step is optional, so any failure keeps the draft as written.
    """
    def self_check(state: ChapterState) -> dict[str, Any]:
        corrected = state.revise_scope == "prose" and not state.language_retry
        if corrected or not state.n7_prose.strip():
            return {}
        task = {
            "chapter_brief": _chapter_brief(state, l2_store),
            "beat_sheet": state.n5_beat_sheet.model_dump() if state.n5_beat_sheet else {},
            **_lies(l2_store, state.chapter_seq, writer=True),
        }
        repeated = repeated_phrases(state.n7_prose, recent_chapters)
        if repeated:
            task["repeated_phrases"] = repeated
        lines = repeated_lines(state.n7_prose, recent_chapters)
        if lines:
            task["repeated_lines"] = lines
        negated = negated_actions(state.n7_prose)
        if negated:
            task["negated_actions"] = negated
        pets = pet_words(state.n7_prose)
        if pets:
            task["pet_words"] = pets
        record = state.chapter_summary.model_dump() if state.chapter_summary else None
        earlier_block = f"<earlier_chapters>\n{earlier_chapters.text}\n</earlier_chapters>\n\n" if earlier_chapters else ""
        prompt = (
            f"{get_prompt('self-check')}\n\n{earlier_block}<plan>\n"
            f"{json.dumps(task, ensure_ascii=False, sort_keys=True, default=str)}\n</plan>\n\n"
            f"<draft>\n{state.n7_prose}\n</draft>\n\n"
            f"<record>\n{json.dumps(record or {}, ensure_ascii=False)}\n</record>"
        )
        try:
            report = _parse_node_output(_ask_self_check(llm, prompt), "Self-check", state.chapter_seq)
        except Exception:
            logger.warning("self-check failed for chapter %s; keeping the draft", state.chapter_seq, exc_info=True)
            return {}
        if report is None:
            return {}
        prose, record, refused = correct_chapter(state.n7_prose, record, report)
        updates: dict[str, Any] = {"n7_prose": prose}
        if record:
            updates["chapter_summary"] = ChapterSummary.model_validate(record)
        if refused:
            logger.info("self-check for chapter %s: refused %d edit(s): %s",
                        state.chapter_seq, len(refused), "; ".join(refused))
        return updates
    return self_check


def make_n8_beta(
    llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any, earlier_chapters: EarlierText = EarlierText()
):
    def n8(state: ChapterState) -> dict[str, Any]:
        ctx = assemble_context(
            "beta-reader",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input={
                "prose": state.n7_prose,
                "chapter_brief": _chapter_brief(state, l2_store),
                "volume_position": _volume_position(l2_store, state.chapter_seq),
                **_genre_promise(l2_store),
                **_book_hook(l2_store, state.chapter_seq),
                "held_back": _held_back(state),
                **_lies(l2_store, state.chapter_seq),
                **_earlier_beta_notes(state),
                "beat_sheet": state.n5_beat_sheet.model_dump() if state.n5_beat_sheet else {},
            },
            system_instruction=get_prompt("beta-reader"),
            earlier_chapters=earlier_chapters,
        )
        report = _run_review(llm, ctx, "verdict", "BetaReader(N8)")
        alerts = review_alerts(report)
        if alerts:
            logger.warning("BetaReader(N8) raised alerts for chapter %s: %s", state.chapter_seq,
                           {key: report[key] for key in report if key.endswith("_alert") and report[key]})
            # Once per attempt: if the alert stands after a revision, the reviewer's own Pass decides.
            if report.get("verdict") == "Pass" and state.revise_loop_count == 0:
                report = {**report, "verdict": "Revise"}

        # Feed-forward: if Revise/Reject, append notes for the next draft
        updates: dict[str, Any] = {"n8_beta_report": report}
        if report.get("verdict") in ("Revise", "Reject"):
            notes = alerts + ([str(report["revision_notes"])] if report.get("revision_notes") else [])
            if notes:
                updates["revise_notes"] = state.revise_notes + [f"BetaReader: {'; '.join(notes)}"]
        return updates
    return n8


def make_n9_critic(llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any):
    def n9(state: ChapterState) -> dict[str, Any]:
        ctx = assemble_context(
            "book-critic",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input={"prose": state.n7_prose},  # no beta report: it may tell the truth, and these notes reach the writer
            system_instruction=get_prompt("book-critic"),
        )
        report = _run_review(llm, ctx, "overall_verdict", "BookCritic(N9)")

        # Feed-forward: if Revise/Reject, append notes on the writing. theme_re_anchor is meant for
        # the next chapter, so it only stands in when there is nothing else to go on.
        updates: dict[str, Any] = {"n9_critic_report": report}
        if report.get("overall_verdict") in ("Revise", "Reject"):
            notes = report.get("revision_notes") or report.get("theme_re_anchor")
            if notes:
                updates["revise_notes"] = state.revise_notes + [f"BookCritic: {notes}"]
        return updates
    return n9


def make_n10_cover(llm: LLMType, l2_store: L2Store, l1_buffer: Any, l3_builder: Any):
    def n10(state: ChapterState) -> dict[str, Any]:
        ctx = assemble_context(
            "cover-designer",
            l2_store,
            l1_buffer,
            l3_builder,
            task_input={
                "chapter_seq": state.chapter_seq,
                "prose": state.n7_prose,
            },
            system_instruction=get_prompt("cover-designer"),
        )
        parsed = _parse_node_output(llm(ctx), "N10", state.chapter_seq)
        default = {
            "cover_image_prompt": "",
            "chapter_title_page_prompt": "",
            "character_cards": [],
            "visual_style_dna": {
                "art_style": "",
                "color_palette": "",
                "lighting_mood": "",
                "compositional_rules": "",
            },
        }
        output = parsed if parsed is not None else default
        return {"n10_cover_output": output,
                "fallbacks": _mark_fallback(state, "N10", None if parsed is not None else "unparseable output")}
    return n10
