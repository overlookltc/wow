"""Stateless PostgreSQL-backed novel orchestrator with single-transaction commits."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import psycopg

from ai_novel.db.chapter_repo import ChapterRecord, ChapterRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.factory.language_check import MAX_FOREIGN_CHARS, count_foreign, foreign_passages, in_english
from ai_novel.factory.quality_gate import (
    N9_LOW_SCORE_LIMIT,
    has_invalid_scores,
    low_scores as _low_scores,
    review_alerts,
    scores_below_thresholds as _scores_below_thresholds,
)
from ai_novel.interact.models import CharacterCandidate, CharacterPoll, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.earlier_text import format_earlier_chapters
from ai_novel.memory.l1_buffer import L1Buffer, closing_excerpt
from ai_novel.memory.repeated_phrases import RECENT_CHAPTERS
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.seed_manager import locate_volume
from ai_novel.models import ChapterState, EnhancedDirection, ProjectManifest, SeedOperation
from ai_novel.orchestrator.init_phase import InitPhaseRunner, ProjectAlreadyExists
from ai_novel.orchestrator.scheduler import (
    TimeSlottedScheduler,
    as_utc,
    compute_next_scheduled,
    parse_window,
    wall_clock,
)
from ai_novel.utils import default_chapter_title, is_placeholder, project_id_from, shorten, validate_path_segment

logger = logging.getLogger(__name__)

# Full graph attempts per chapter (each attempt re-runs N4 with fresh revise budget).
MAX_CHAPTER_ATTEMPTS = 3

__all__ = [
    "MAX_CHAPTER_ATTEMPTS",
    "NovelOrchestrator",
    "ProjectAlreadyExists",
    "evaluate_attempt",
    "locate_volume",
]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip() and not is_placeholder(item)]


def _text(value: Any, default: str = "") -> str:
    """Model text as a non-empty string, or the default for null and other types."""
    return value.strip() if isinstance(value, str) and value.strip() else default


def evaluate_attempt(result: dict[str, Any], thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify one graph run: passed, or failed with kind + reviewer + reasons."""
    from ai_novel.agents.nodes import character_veto, veto_reason

    audit = result.get("n3_character_audit")
    if not isinstance(audit, dict):
        audit = {}
    if character_veto(audit):
        return {
            "passed": False,
            "kind": "quality",
            "reviewer": "N3",
            "verdict": "Veto",
            "reasons": [f"Character veto: {veto_reason(audit)}"],
        }
    prose = (result.get("n7_prose") or "").strip()
    if not prose:
        return {
            "passed": False,
            "kind": "quality",
            "reviewer": "N7",
            "verdict": "Reject",
            "reasons": ["the chapter text is empty"],
        }
    if count_foreign(prose) > MAX_FOREIGN_CHARS:
        return {
            "passed": False,
            "kind": "quality",
            "reviewer": "the language check",
            "verdict": "Reject",
            "reasons": [f"Parts of the chapter are not in English: {'; '.join(foreign_passages(prose))}"],
        }
    n8 = result.get("n8_beta_report")
    if not isinstance(n8, dict):
        n8 = {}
    n9 = result.get("n9_critic_report")
    if not isinstance(n9, dict):
        n9 = {}
    n8_below = _scores_below_thresholds(n8, thresholds)
    if n8.get("verdict") != "Pass" or n8_below:
        reviewer, report, verdict = "N8", n8, n8.get("verdict")
    elif (
        n9.get("overall_verdict") != "Pass"
        or has_invalid_scores(n9)
        or len(_low_scores(n9)) >= N9_LOW_SCORE_LIMIT
    ):
        reviewer, report, verdict = "N9", n9, n9.get("overall_verdict")
    else:
        fallbacks = result.get("fallbacks") or {}
        if fallbacks:
            nodes = ", ".join(sorted(fallbacks))
            return {
                "passed": False,
                "kind": "quality",
                "reviewer": "fallback",
                "verdict": "Reject",
                "reasons": [f"nodes fell back to defaults: {nodes}"],
            }
        return {"passed": True}

    if report.get("review_unavailable"):
        return {
            "passed": False,
            "kind": "review_unavailable",
            "reviewer": reviewer,
            "verdict": verdict,
            "reasons": [f"{reviewer} returned no usable review"],
        }

    reasons: list[str] = []
    if reviewer == "N8":
        reasons += review_alerts(report)
        if report.get("revision_notes"):
            reasons.append(f"Revision notes: {report['revision_notes']}")
    else:
        for key, label in (("revision_notes", "Revision notes"), ("theme_re_anchor", "Return to the theme")):
            if report.get(key):
                reasons.append(f"{label}: {report[key]}")
    low = _low_scores(report)
    if low:
        reasons.append("Low scores: " + ", ".join(low))
    below = _scores_below_thresholds(report, thresholds)
    if below:
        reasons.append("Below threshold: " + ", ".join(below))
    return {
        "passed": False,
        "kind": "quality",
        "reviewer": reviewer,
        "verdict": verdict,
        "reasons": reasons,
    }


def _resolve_chapter_title(beat: Any, summary: Any, prose: str, seq: int) -> str:
    """Beat-sheet title, else N7's summary title, else the prose's first heading."""
    for candidate in (getattr(beat, "chapter_title", ""), getattr(summary, "title", "")):
        if not isinstance(candidate, str):
            continue
        cleaned = re.sub(r"[\r\n]+", " ", candidate).strip()
        if cleaned:
            return cleaned
    for line in prose.splitlines()[:5]:
        if line.startswith("#"):
            heading = re.sub(r"[\r\n]+", " ", line.lstrip("#")).strip()
            if heading:
                return heading
    return default_chapter_title(seq)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in items if not (x in seen or seen.add(x))]


def _derive_project_id(direction: str | EnhancedDirection, name: str | None = None) -> tuple[str, str]:
    """The idea as text, and an ID made from ``name`` or, without one, from the start of the idea."""
    if isinstance(direction, EnhancedDirection):
        direction_str, idea = direction.to_direction_string(), direction.story_seed
    else:
        direction_str = idea = direction
    return direction_str, validate_path_segment(project_id_from(name or idea), field_name="project_id")


# Room for the one or two sentences the genre specialist is asked for; readers see this text.
_SYNOPSIS_CHARS = 600


def _build_initial_manifest(
    project_id: str,
    direction_str: str,
    genre_data: dict[str, Any],
) -> ProjectManifest:
    genre_data = genre_data if isinstance(genre_data, dict) else {}
    raw_titles = genre_data.get("title_candidates")
    title_candidates = (
        [item.strip() for item in raw_titles if isinstance(item, str) and item.strip()]
        if isinstance(raw_titles, list)
        else []
    )
    novel_title = title_candidates[0] if title_candidates else direction_str
    raw_genre = genre_data.get("genre")
    genre_name = raw_genre if isinstance(raw_genre, str) and raw_genre else "pending_proposal"
    raw_logline = genre_data.get("logline")
    synopsis = shorten(raw_logline, _SYNOPSIS_CHARS) if isinstance(raw_logline, str) else ""
    tags = _string_list(genre_data.get("tropes"))[:5]
    return ProjectManifest(
        project_id=project_id,
        status="init",
        title=novel_title,
        genre=genre_name,
        synopsis=synopsis,
        tags=tags,
        created_at=datetime.now(timezone.utc),
    )


class NovelOrchestrator:
    """Stateless orchestrator backed solely by PostgreSQL 16 + pgvector."""

    def __init__(self, llm: Any = None):
        self.llm = llm
        self._projects = ProjectRepository()
        self._chapters = ChapterRepository()
        self._queue = QueueRepository()
        self._scheduler = TimeSlottedScheduler()
        self.last_proposal: str | None = None

    @staticmethod
    def _lock_schedule_windows(conn: psycopg.Connection[Any]) -> None:
        """Serialize window checks: they span all projects, the project lock only one.

        Held until the transaction ends, so the next check sees the committed window.
        """
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('schedule:windows', 0))")

    def _lock_unpublished_chapter(
        self, conn: psycopg.Connection[Any], project_id: str, chapter_seq: int
    ) -> ProjectManifest:
        """Lock the project row and require ``chapter_seq`` to still be the next chapter.

        The advisory lock lives on its own connection and can be lost while the LLM
        is writing. Another worker may then publish this chapter, and restoring the
        checkpoint or suspending the project would damage that published state.
        """
        conn.execute(
            "SELECT 1 FROM projects WHERE project_id = %s FOR NO KEY UPDATE", (project_id,)
        )
        manifest = self._projects.get(project_id, conn=conn)
        if manifest is None:
            raise ValueError(f"Project '{project_id}' not found.")
        expected = int(manifest.progress.get("current_chapter", 0) or 0) + 1
        if chapter_seq != expected:
            raise ValueError(
                f"chapter_seq {chapter_seq} is not the next chapter ({expected}); "
                "another worker published it during generation"
            )
        return manifest

    def init_project_with_proposal(
        self, direction: str | EnhancedDirection, project_name: str | None = None
    ) -> tuple[str, str]:
        """Run 4 LLM steps in memory, then atomically persist project + 13 L2 + L1 rows."""
        direction_str, project_id = _derive_project_id(direction, project_name)
        if self._projects.get(project_id) is not None:
            raise ProjectAlreadyExists(project_id)

        runner = InitPhaseRunner(project_id, self.llm)
        proposal = runner.run(direction)
        manifest = _build_initial_manifest(
            project_id,
            direction_str,
            runner.l2.read_payload("Genre_Engine"),
        )
        runner.persist(manifest)
        self.last_proposal = proposal
        return project_id, proposal

    def init_project(self, direction: str | EnhancedDirection) -> str:
        project_id, _ = self.init_project_with_proposal(direction)
        return project_id

    def confirm_project(
        self,
        project_id: str,
        preferred_time_window: str | None = None,
        max_chapters_per_day: int = 1,
        force: bool = False,
    ) -> dict[str, Any]:
        """Confirm a project and start serialization inside an advisory-locked PG transaction."""
        try:
            safe_id = validate_path_segment(project_id, field_name="project_id")
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if isinstance(max_chapters_per_day, bool) or max_chapters_per_day < 1:
            return {"status": "error", "message": "max_chapters_per_day must be at least 1"}
        if preferred_time_window == "":
            preferred_time_window = None
        if preferred_time_window:
            try:
                parse_window(preferred_time_window)
            except (ValueError, TypeError) as exc:
                return {"status": "error", "message": str(exc)}

        self._scheduler.ensure_config()
        with PGPool.advisory_lock(f"project:{safe_id}") as acquired:
            if not acquired:
                return {"status": "locked", "message": "Another cycle is running"}
            with PGPool.transaction() as conn:
                manifest = self._projects.get(safe_id, conn=conn)
                if manifest is None:
                    return {"status": "error", "message": f"Project {safe_id} not found"}

                if preferred_time_window and not force:
                    self._lock_schedule_windows(conn)
                    try:
                        conflicts = self._scheduler.detect_conflicts(
                            safe_id, preferred_time_window, conn=conn
                        )
                    except ValueError as exc:
                        return {"status": "error", "message": str(exc)}
                    if conflicts:
                        suggestions = self._scheduler.suggest_alternatives(conn=conn)
                        return {
                            "status": "conflict",
                            "conflicts": conflicts,
                            "suggestions": suggestions,
                            "message": "Time window conflict detected. Use --force to override.",
                        }

                now = datetime.now(timezone.utc)
                new_schedule = {
                    **manifest.schedule,
                    "frequency_hours": int(manifest.schedule.get("frequency_hours", 24) or 24),
                    "preferred_time_window": preferred_time_window,
                    "max_chapters_per_day": max_chapters_per_day,
                    "next_scheduled_at": now.isoformat(),
                }
                self._projects.update_status(
                    safe_id, "serializing", confirmed_at=now, conn=conn
                )
                self._projects.update_schedule(safe_id, new_schedule, conn=conn)
                self._queue.upsert(safe_id, now, conn=conn)

        return {"status": "confirmed", "project_id": safe_id}

    def config_project(
        self,
        project_id: str,
        preferred_time_window: str | None = None,
        max_chapters_per_day: int | None = None,
        title: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Update project schedule/title atomically under a per-project advisory lock."""
        try:
            safe_id = validate_path_segment(project_id, field_name="project_id")
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if max_chapters_per_day is not None and (
            isinstance(max_chapters_per_day, bool) or max_chapters_per_day < 1
        ):
            return {"status": "error", "message": "max_chapters_per_day must be at least 1"}
        if preferred_time_window is not None and preferred_time_window != "":
            try:
                parse_window(preferred_time_window)
            except (ValueError, TypeError) as exc:
                return {"status": "error", "message": str(exc)}

        self._scheduler.ensure_config()
        with PGPool.advisory_lock(f"project:{safe_id}") as acquired:
            if not acquired:
                return {"status": "locked", "message": "Another cycle is running"}
            with PGPool.transaction() as conn:
                manifest = self._projects.get(safe_id, conn=conn)
                if manifest is None:
                    return {"status": "error", "message": f"Project {safe_id} not found"}

                if preferred_time_window == "":
                    new_window = None
                elif preferred_time_window is None:
                    new_window = manifest.schedule.get("preferred_time_window")
                else:
                    new_window = preferred_time_window

                new_max = (
                    int(manifest.schedule.get("max_chapters_per_day", 1) or 1)
                    if max_chapters_per_day is None
                    else max_chapters_per_day
                )

                if new_window:
                    try:
                        parse_window(new_window)
                    except (ValueError, TypeError) as exc:
                        return {"status": "error", "message": str(exc)}

                if new_window and not force:
                    self._lock_schedule_windows(conn)
                    try:
                        conflicts = self._scheduler.detect_conflicts(
                            safe_id, new_window, conn=conn
                        )
                    except ValueError as exc:
                        return {"status": "error", "message": str(exc)}
                    if conflicts:
                        suggestions = self._scheduler.suggest_alternatives(conn=conn)
                        return {
                            "status": "conflict",
                            "conflicts": conflicts,
                            "suggestions": suggestions,
                            "message": "Time window conflict detected. Use --force to override.",
                        }

                new_schedule = dict(manifest.schedule)
                new_schedule["preferred_time_window"] = new_window
                new_schedule["max_chapters_per_day"] = new_max
                updated = self._projects.update_schedule(safe_id, new_schedule, conn=conn)
                if title is not None:
                    updated = self._projects.update_title(safe_id, title, conn=conn)
                assert updated is not None

                if preferred_time_window is not None and updated.status in (
                    "serializing",
                    "suspended",
                ):
                    now_utc = datetime.now(timezone.utc)
                    local_now = wall_clock(now_utc, self._scheduler.config.timezone)
                    freq_hours = int(new_schedule.get("frequency_hours", 24) or 24)
                    next_at = as_utc(compute_next_scheduled(local_now, freq_hours, new_window))
                    self._queue.upsert(safe_id, next_at, conn=conn)

        return {"status": "configured", "project_id": safe_id}

    def run_chapter_for_project(self, project_id: str, chapter_seq: int) -> dict[str, Any]:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        manifest = self._projects.get(safe_id)
        if manifest is None or manifest.status not in ("serializing", "suspended"):
            raise ValueError(f"Project '{safe_id}' is not serializing.")
        expected = int(manifest.progress.get("current_chapter", 0) or 0) + 1
        if chapter_seq != expected:
            raise ValueError(
                f"chapter_seq {chapter_seq} is not the next chapter ({expected})"
            )

        cp = CheckpointManager(safe_id)
        l2_store = L2Store(safe_id)
        l1_buffer = L1Buffer(safe_id)
        l3_builder = L3Builder(safe_id)
        missing = l3_builder.missing_vectors()
        if missing:
            logger.warning(
                "%s: searches skip %d older passages that have no vector; run `ai-novel reindex %s` to bring them back",
                safe_id, missing, safe_id,
            )
        cp.save(chapter_seq)
        published = self._chapters.published_before(safe_id, before_seq=chapter_seq)
        recent_chapters = [content for _, content in published[-RECENT_CHAPTERS:]]
        earlier_chapters = format_earlier_chapters(published)
        graph = build_chapter_factory(
            self.llm, l2_store, l1_buffer, l3_builder, recent_chapters, earlier_chapters
        )

        revise_notes: list[str] = []
        result: dict[str, Any] = {}

        # Pre-loop: convergence + seed health check
        try:
            sg = l2_store.read_payload("Story_Graph")
            from ai_novel.memory.seed_manager import SeedManager, build_volume_gates

            sm = SeedManager(sg.get("seed_pool", {}))
            if not sm.convergence_protocol.per_volume_gates:
                sm.convergence_protocol.per_volume_gates = build_volume_gates(
                    sg.get("volume_structure")
                )
            sm.compute_health(chapter_seq)
            for alert in sm.health.alerts[:3]:
                revise_notes.append(
                    f"SeedAlert: {alert.get('seed_id', '')} — "
                    f"{alert.get('reason', '')} — {alert.get('action', '')}"
                )
            vol, chapter_in_vol = locate_volume(sg.get("volume_structure"), chapter_seq)
            convergence_result = sm.convergence_check(vol, chapter_in_vol)
            if convergence_result.get("gate") == "FAIL":
                revise_notes.append(f"CONVERGENCE FAIL: {convergence_result.get('message', '')}")
            elif convergence_result.get("gate") == "WARN":
                revise_notes.append(f"CONVERGENCE WARN: {convergence_result.get('message', '')}")
        except Exception:
            logger.warning(
                "seed health / convergence check failed for %s ch%s",
                safe_id, chapter_seq, exc_info=True,
            )

        # Pre-loop: POV balance check
        try:
            from ai_novel.memory.pov_registry import POVRegistry

            pov_reg = POVRegistry(safe_id)
            balance = pov_reg.balance_check()
            if balance.get("hard_constraint_triggered"):
                rules = pov_reg.get_balance_rules()
                if balance.get("protag_ratio", 1.0) < rules.protagonist_min_ratio:
                    revise_notes.append(
                        "HARD CONSTRAINT: protagonist POV required — protagonist ratio below minimum"
                    )
                else:
                    revise_notes.append(
                        f"HARD CONSTRAINT: protagonist POV required — "
                        f"{balance.get('consecutive_non_protag', 0)} consecutive non-protagonist "
                        f"chapters (limit {rules.max_consecutive_non_protag})"
                    )
        except Exception:
            logger.warning(
                "POV balance check failed for %s ch%s", safe_id, chapter_seq, exc_info=True
            )

        if manifest.quality_gate.get("breathing_time_required"):
            revise_notes.append(
                "BREATHING CHAPTER REQUIRED: tension must be <3, no new crises, "
                "focus on character reflection and bonding"
            )

        failures: list[dict[str, Any]] = []
        logical_checkpoint_ref = f"pg://checkpoints/{safe_id}/ch{chapter_seq:03d}"
        for attempt in range(MAX_CHAPTER_ATTEMPTS):
            feedback = (
                [
                    f"Last attempt was rejected by {failures[-1]['reviewer']} ({failures[-1]['verdict']}): {r}"
                    for r in failures[-1]["reasons"]
                ]
                if failures
                else []
            )
            config = {"configurable": {"thread_id": f"{safe_id}-ch{chapter_seq}-a{attempt}"}}
            state = ChapterState(
                project_id=safe_id,
                chapter_seq=chapter_seq,
                l2_snapshot_path=logical_checkpoint_ref,
                reject_count=attempt,
                revise_loop_count=0,
                revise_notes=_dedupe(revise_notes + feedback),
            )
            self._apply_reader_decisions(safe_id, chapter_seq, state)
            result = graph.invoke(state, config=config)  # type: ignore[arg-type]

            thresholds = l2_store.read_payload("QA_Thresholds")
            outcome = evaluate_attempt(result, thresholds=thresholds or None)
            if outcome["passed"]:
                with PGPool.transaction() as conn:
                    current = self._lock_unpublished_chapter(conn, safe_id, chapter_seq)
                    if current.status == "suspended":
                        self._projects.update_status(safe_id, "serializing", conn=conn)
                return in_english(result)
            failures.append(
                {"attempt": attempt + 1, **{k: v for k, v in outcome.items() if k != "passed"}}
            )
            logger.warning(
                "Chapter %s attempt %d/%d failed (%s by %s): %s",
                chapter_seq, attempt + 1, MAX_CHAPTER_ATTEMPTS,
                outcome["kind"], outcome["reviewer"], outcome["reasons"],
            )
            with PGPool.transaction() as conn:
                self._lock_unpublished_chapter(conn, safe_id, chapter_seq)
                cp.restore(chapter_seq, conn=conn)

        # Circuit breaker: every attempt failed — suspend and record why.
        kinds = {f["kind"] for f in failures}
        with PGPool.transaction() as conn:
            current = self._lock_unpublished_chapter(conn, safe_id, chapter_seq)
            quality_gate = dict(current.quality_gate)
            quality_gate["circuit_breaker_triggered_at_chapter"] = chapter_seq
            quality_gate["last_reject_count"] = len(failures)
            quality_gate["last_failure_kind"] = kinds.pop() if len(kinds) == 1 else "mixed"
            quality_gate["failed_attempts"] = failures
            suspended = current.model_copy(
                update={"status": "suspended", "quality_gate": quality_gate}
            )
            self._projects.upsert(suspended, conn=conn)
        return result

    def build_queue_update(
        self,
        manifest: ProjectManifest,
        chapter_seq: int,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Compute the ``queue_update`` payload for single-transaction ``final_commit``."""
        moment = as_utc(now) if now is not None else datetime.now(timezone.utc)
        local = wall_clock(moment, self._scheduler.config.timezone)
        freq = manifest.schedule.get("frequency_hours", 24)
        window = manifest.schedule.get("preferred_time_window")
        try:
            next_at = as_utc(compute_next_scheduled(local, freq, window))
        except (ValueError, TypeError):
            logger.warning(
                "invalid preferred_time_window %r for %s; scheduling without window",
                window, manifest.project_id,
            )
            next_at = as_utc(compute_next_scheduled(local, freq, None))
        return {
            "chapter_seq": chapter_seq,
            "next_scheduled_at": next_at,
            "day": local.date(),
        }

    def record_manual_chapter(self, project_id: str) -> None:
        """Keep the scheduler queue aligned after a CLI continue/run commit."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        now = datetime.now(timezone.utc)
        with PGPool.transaction() as conn:
            manifest = self._projects.get(safe_id, conn=conn)
            if manifest is None:
                raise ValueError(f"Project '{safe_id}' not found.")
            current = int(manifest.progress.get("current_chapter", 0) or 0)
            queue_update = self.build_queue_update(manifest, current, now=now)
            next_at = queue_update["next_scheduled_at"]
            if self._queue.get(safe_id, conn=conn) is None:
                self._queue.upsert(safe_id, now, conn=conn)
            self._queue.record_run(
                safe_id,
                current,
                next_at,
                day=queue_update["day"],
                conn=conn,
            )
            new_schedule = {**manifest.schedule, "next_scheduled_at": next_at.isoformat()}
            self._projects.update_schedule(safe_id, new_schedule, conn=conn)

    def final_commit(
        self,
        project_id: str,
        result: dict[str, Any],
        *,
        queue_update: dict[str, Any] | None = None,
    ) -> None:
        """Commit a generated chapter in a single ACID PostgreSQL transaction.

        Any failure across L1 / L2 / L3 / chapters / projects / publishing_queue
        rolls back the entire transaction cleanly. Post-commit reader interaction
        creation runs outside the transaction as best-effort.
        """
        safe_id = validate_path_segment(project_id, field_name="project_id")
        prose = result.get("n7_prose")
        if not isinstance(prose, str) or not prose.strip():
            raise ValueError("Cannot commit a chapter with empty prose.")

        with PGPool.transaction() as conn:
            row = conn.execute(
                """
                SELECT status, progress, schedule, quality_gate
                FROM projects
                WHERE project_id = %s
                FOR UPDATE
                """,
                (safe_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Project '{safe_id}' not found.")
            if row["status"] != "serializing":
                raise ValueError(
                    f"Project '{safe_id}' is not serializing (status={row['status']}); cannot commit."
                )
            progress = dict(row["progress"] or {})
            committed = int(progress.get("current_chapter", 0) or 0)
            expected_seq = committed + 1
            chapter_seq = result.get("chapter_seq")
            if (
                isinstance(chapter_seq, bool)
                or not isinstance(chapter_seq, int)
                or chapter_seq != expected_seq
            ):
                raise ValueError(
                    f"chapter_seq {chapter_seq!r} does not match the next chapter ({expected_seq})"
                )

            manifest = self._commit_chapter(
                safe_id,
                result,
                conn=conn,
                queue_update=queue_update,
            )

        # Post-commit, best-effort: the chapter is already durably published.
        seq = int(manifest.progress.get("current_chapter", 0) or 0)
        try:
            chapter_state = ChapterState(
                project_id=safe_id,
                chapter_seq=seq,
                n5_beat_sheet=result.get("n5_beat_sheet"),
                chapter_summary=result.get("chapter_summary"),
                n7_prose=result.get("n7_prose") or "",
            )
            self._auto_create_interactions(safe_id, seq, chapter_state)
        except Exception:
            logger.exception(
                "Creating reader interactions failed for %s chapter %s", safe_id, seq
            )

    def _commit_chapter(
        self,
        project_id: str,
        result: dict[str, Any],
        *,
        conn: psycopg.Connection[Any],
        queue_update: dict[str, Any] | None = None,
    ) -> ProjectManifest:
        """Write L1, L2, L3, chapter row, project progress, and optional queue update on ``conn``."""
        l2_store = L2Store(project_id)
        l1_buffer = L1Buffer(project_id)
        l3_builder = L3Builder(project_id)

        manifest = self._projects.get(project_id, conn=conn)
        if manifest is None:
            raise ValueError(f"Project '{project_id}' not found.")

        beat_sheet = result.get("n5_beat_sheet")
        beat_sheet_dict = beat_sheet.model_dump() if beat_sheet else {}
        if not isinstance(beat_sheet_dict, dict):
            beat_sheet_dict = {}
        state_deltas = beat_sheet_dict.get("state_deltas")
        if not isinstance(state_deltas, dict):
            state_deltas = {}
        prose = result.get("n7_prose", "")
        seq = int(manifest.progress.get("current_chapter", 0) or 0) + 1
        chapter_id = f"CH_{seq:03d}"
        if beat_sheet_dict:
            beat_sheet_dict["chapter_id"] = chapter_id

        quality_gate = dict(manifest.quality_gate)
        quality_gate.pop("breathing_time_required", None)

        # Update L1 sliding windows
        l1_buffer.append_beat_sheet(chapter_id, beat_sheet_dict, state_deltas, conn=conn)
        l1_buffer.append_event(f"[Event]: Generated {chapter_id}", conn=conn)
        l1_buffer.append_prose(chapter_id, closing_excerpt(prose), conn=conn)

        # Update L1 chapter summary
        chapter_summary = result.get("chapter_summary")
        if chapter_summary is not None:
            chapter_summary.chapter_id = chapter_id
            l1_buffer.append_chapter_summary(chapter_summary, conn=conn)
        else:
            from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary

            chapter_summary = derive_chapter_summary(
                beat_sheet_dict,
                result.get("n3_character_audit"),
                chapter_id,
                beat_sheet_dict.get("chapter_title", "") if beat_sheet_dict else "",
            )
            if chapter_summary is not None:
                l1_buffer.append_chapter_summary(chapter_summary, conn=conn)
                logger.info(
                    "Chapter %s summary auto-derived from beat_sheet (Agent 7 [SUMMARY_JSON] was absent)",
                    chapter_id,
                )
            else:
                logger.warning(
                    "Chapter %s has no chapter_summary — Character_Graph, Timeline, and L3 event indexing will be skipped",
                    chapter_id,
                )

        # L3 semantic indexing (pgvector)
        l3_builder.index_chapter(chapter_id, prose, conn=conn)

        # Character_Graph update from chapter summary
        resolved_char_ids: dict[int, str] = {}
        cg = None
        try:
            if chapter_summary is not None:
                from ai_novel.memory.character_graph import CharacterGraph
                from ai_novel.memory.graph_validator import GraphValidator

                cg_doc = l2_store.read("Character_Graph", conn=conn)
                cg = CharacterGraph(cg_doc.payload if cg_doc else {})

                def _ensure_character(raw_id: str, char_type: str = "supporting", tier: str = "B"):
                    raw = raw_id.strip()
                    node = cg.get_node(raw) or cg.find_node_by_name(raw)
                    created = node is None
                    if created:
                        cid = raw if raw.startswith(("PROTAG", "CHAR_")) else cg.allocate_char_id()
                        node = cg.get_or_create_node(cid, name=raw, char_type=char_type, tier=tier)
                    return node, created

                n3_audit = result.get("n3_character_audit")
                if not isinstance(n3_audit, dict):
                    n3_audit = {}
                new_chars = n3_audit.get("new_characters_detected", [])
                if not isinstance(new_chars, list):
                    new_chars = []
                for nc in new_chars:
                    if isinstance(nc, dict) and nc.get("name"):
                        raw_name = nc["name"]
                        if not isinstance(raw_name, str) or not raw_name.strip() or is_placeholder(raw_name):
                            continue
                        if cg.find_node_by_name(raw_name) is not None:
                            continue
                        cid = cg.allocate_char_id()
                        role = _text(nc.get("role"), "cameo")
                        tier = {
                            "core_supporting": "A",
                            "supporting": "B",
                            "recurring": "B",
                            "cameo": "C",
                        }.get(role, "C")
                        cg.get_or_create_node(cid, name=raw_name, char_type=role, tier=tier)
                        cg.add_appearance(
                            cid,
                            chapter_id,
                            role=role,
                            key_action=f"First appearance: {_text(nc.get('relationship_to_protagonist'))}",
                        )
                        logger.info(
                            "Auto-registered new character: %s (tier=%s, role=%s)",
                            raw_name, tier, role,
                        )

                for delta in chapter_summary.state_changes.character_deltas:
                    node, _ = _ensure_character(delta.id)
                    resolved_char_ids[id(delta)] = node.char_id
                    cg.add_appearance(
                        node.char_id,
                        chapter_id,
                        role=node.type or "supporting",
                        key_action=delta.arc_stage_progress or "",
                    )
                    if delta.location_change:
                        parts = re.split(r"→|->", delta.location_change)
                        node.location = {
                            "current": parts[-1].strip() if len(parts) > 1 else delta.location_change,
                            "previous": parts[0].strip() if len(parts) > 1 else "",
                        }
                    if delta.relationship_change:
                        parts = re.split(
                            r"\s*[:：]\s*", delta.relationship_change.strip(), maxsplit=1
                        )
                        if len(parts) == 2:
                            target_name = parts[0].strip()
                            new_rel = parts[1].strip()
                            if target_name and new_rel:
                                target_node, target_created = _ensure_character(target_name)
                                if target_created:
                                    already_logged = any(
                                        item.char_id == target_node.char_id
                                        and item.chapter == chapter_id
                                        for item in cg.appearance_log
                                    )
                                    if not already_logged:
                                        cg.add_appearance(
                                            target_node.char_id,
                                            chapter_id,
                                            role=target_node.type or "supporting",
                                            key_action=(
                                                f"Relationship change: {node.name}→{target_node.name} ({new_rel})"
                                            ),
                                        )
                                cg.add_edge(node.char_id, target_node.char_id, relation_type=new_rel)

                cg.update_metrics()
                orphan_alerts = GraphValidator(cg).check_orphan_nodes()
                if orphan_alerts:
                    logger.warning("Orphan character nodes: %s", orphan_alerts)
                cg_doc_new = l2_store.read("Character_Graph", conn=conn)
                if cg_doc_new:
                    cg_doc_new.payload = cg.to_payload()
                    cg_doc_new.updated_by = "final-commit"
                    l2_store.write(cg_doc_new, conn=conn)
        except Exception:
            logger.exception("Character_Graph update failed for %s", chapter_id)
            raise

        # Update L2 from state_deltas
        actors_delta = state_deltas.get("actors")
        if isinstance(actors_delta, dict):
            for actor_id, delta in actors_delta.items():
                if not isinstance(actor_id, str) or not isinstance(delta, dict):
                    continue
                pm = l2_store.read("Psycho_Matrix", conn=conn)
                if pm:
                    actors = pm.payload.get("actors")
                    if not isinstance(actors, list):
                        actors = []
                        pm.payload["actors"] = actors
                    found = False
                    for a in actors:
                        if isinstance(a, dict) and a.get("actor_id") == actor_id:
                            a.update(delta)
                            found = True
                    if not found:
                        actors.append({"actor_id": actor_id, **delta})
                    pm.updated_by = "final-commit"
                    l2_store.write(pm, conn=conn)

        locations_delta = state_deltas.get("locations")
        if isinstance(locations_delta, dict):
            for loc_id, delta in locations_delta.items():
                if not isinstance(loc_id, str) or not isinstance(delta, dict):
                    continue
                wc = l2_store.read("World_Codex", conn=conn)
                if wc:
                    active_locations = wc.payload.get("active_locations")
                    if not isinstance(active_locations, list):
                        active_locations = []
                    for loc in active_locations:
                        if isinstance(loc, dict) and loc.get("loc_id") == loc_id:
                            loc.update(delta)
                    wc.updated_by = "final-commit"
                    l2_store.write(wc, conn=conn)

        # N4 -> Story_Graph: seed state machine
        from ai_novel.memory.seed_manager import SeedManager

        raw_n4_decision = result.get("n4_narrative_decision")
        n4_decision = raw_n4_decision if isinstance(raw_n4_decision, dict) else {}
        sg = l2_store.read("Story_Graph", conn=conn)
        if sg:
            sm = SeedManager(sg.payload.get("seed_pool", {}))
            touched_seed_ids: set[str] = set()
            seed_ops = n4_decision.get("seed_operations")
            if isinstance(seed_ops, list) and seed_ops:
                touched_seed_ids.update(
                    str(op.get("seed_id", ""))
                    for op in seed_ops
                    if isinstance(op, dict) and op.get("seed_id")
                )
                sm.apply_operations(seed_ops, chapter_id)

            def next_seed_id() -> str:
                highest = 0
                for seed in sm.seeds:
                    raw = str(seed.seed_id)
                    if not raw.startswith("SED_"):
                        continue
                    try:
                        highest = max(highest, int(raw.split("_", 1)[1]))
                    except ValueError:
                        continue
                return f"SED_{highest + 1:03d}"

            for seed_title in _string_list(n4_decision.get("seeds_to_plant")):
                new_seed = sm.plant_seed(next_seed_id(), seed_title, chapter=chapter_id)
                touched_seed_ids.add(new_seed.seed_id)
            for seed_title in _string_list(n4_decision.get("seeds_to_resolve")):
                for s in sm.seeds:
                    if seed_title in (s.seed_id, s.title, s.content) and s.status != "resolved":
                        sm.apply_operation(
                            SeedOperation(
                                seed_id=s.seed_id,
                                new_status="resolved",
                                reason=f"Legacy resolve: {seed_title}",
                                chapter=chapter_id,
                            )
                        )
                        break

            sm.increment_dormancy(exclude_ids=touched_seed_ids)
            sm.compute_health(seq)
            sg.payload["seed_pool"] = sm.to_payload()
            if sg.payload.get("lie_ledger"):
                from ai_novel.memory.lie_ledger import record_chapter

                review = result.get("n8_beta_report")
                checks = review.get("lie_checks") if isinstance(review, dict) else None
                sg.payload["lie_ledger"] = record_chapter(sg.payload["lie_ledger"], seq, checks)
            sg.updated_by = "final-commit"
            l2_store.write(sg, conn=conn)

        # Timeline_Engine: record chapter events + snapshot
        chapter_event_ids: list[str] = []
        from ai_novel.memory.timeline_engine import TimelineEngine

        tl = TimelineEngine(project_id)
        try:
            if chapter_summary:
                for evt in chapter_summary.key_events:
                    event_id = tl.add_event(
                        chapter=chapter_id,
                        event_type=evt.event_type,
                        description=evt.outcome,
                        characters=evt.characters_involved,
                        location=evt.location,
                        conn=conn,
                    )
                    chapter_event_ids.append(event_id)
                char_states: dict[str, dict[str, Any]] = {}
                for delta in chapter_summary.state_changes.character_deltas:
                    cid = resolved_char_ids.get(id(delta))
                    if cid is None and cg is not None:
                        node = cg.get_node(delta.id) or cg.find_node_by_name(delta.id)
                        cid = node.char_id if node is not None else delta.id
                    elif cid is None:
                        cid = delta.id
                    state_entry: dict[str, Any] = {"arc_stage_progress": delta.arc_stage_progress}
                    if delta.stress_level is not None:
                        state_entry["stress_level"] = delta.stress_level
                    if delta.moral_position is not None:
                        state_entry["moral_position"] = delta.moral_position
                    if delta.location_change:
                        parts = re.split(r"→|->", delta.location_change)
                        state_entry["location"] = (
                            parts[-1].strip() if len(parts) > 1 else delta.location_change
                        )
                    char_states[cid] = state_entry
                tl.store_snapshot(chapter_id, "", char_states, {}, [], conn=conn)

                pov_decision_for_fb = n4_decision.get("pov_decision")
                if not isinstance(pov_decision_for_fb, dict):
                    pov_decision_for_fb = {}
                fb = (
                    pov_decision_for_fb.get("flashback_annotation")
                    or n4_decision.get("flashback_annotation")
                )
                if not isinstance(fb, dict):
                    fb = {}
                fb_flag = (
                    pov_decision_for_fb.get("flashback_enabled")
                    or n4_decision.get("flashback_enabled")
                )
                if isinstance(fb_flag, str):
                    fb_flag = fb_flag.strip().lower() in ("true", "yes", "1")
                if fb.get("enabled") or fb_flag is True:
                    tl.add_flashback(
                        present_chapter=chapter_id,
                        story_time=_text(fb.get("story_time")),
                        pov_character=_text(fb.get("pov_character"), "PROTAG"),
                        trigger=_text(fb.get("trigger")),
                        duration=_text(fb.get("flashback_type"), "partial_scene"),
                        key_revelation=_text(fb.get("key_revelation")),
                        conn=conn,
                    )
        except Exception:
            logger.exception("Timeline_Engine update failed for %s", chapter_id)
            raise

        # POV_Registry: record chapter assignment
        try:
            from ai_novel.memory.pov_registry import POVRegistry

            pov_reg = POVRegistry(project_id)
            pov_decision = n4_decision.get("pov_decision")
            if not isinstance(pov_decision, dict):
                pov_decision = {}
            selected_pov = pov_decision.get("selected_pov") or "PROTAG"
            if not isinstance(selected_pov, str) or not selected_pov.strip():
                selected_pov = "PROTAG"
            distance = pov_decision.get("narrative_distance")
            if not isinstance(distance, str) or not distance.strip():
                distance = "close"
            existing_pov = pov_reg.load(conn=conn)
            registered_ids = {
                pc.get("char_id")
                for pc in existing_pov.get("pov_characters", [])
                if isinstance(pc, dict)
            }
            if selected_pov not in registered_ids:
                pov_reg.register_pov(selected_pov, chapter_id, distance=distance, conn=conn)
            pov_reg.assign_chapter(chapter_id, selected_pov, distance=distance, conn=conn)

            if chapter_summary:
                pov_data = pov_reg.load(conn=conn)
                for pc in pov_data.get("pov_characters", []):
                    if isinstance(pc, dict) and pc.get("char_id") == selected_pov:
                        knowledge_model = pc.get("knowledge_model")
                        if not isinstance(knowledge_model, dict):
                            knowledge_model = {}
                            pc["knowledge_model"] = knowledge_model
                        known_events = knowledge_model.get("known_events")
                        if not isinstance(known_events, list):
                            known_events = []
                            knowledge_model["known_events"] = known_events
                        known_events.extend(chapter_event_ids)
                        break
                pov_reg.save(pov_data, conn=conn)
        except Exception:
            logger.exception("POV_Registry update failed for %s", chapter_id)
            raise

        # Tension tracking
        try:
            tension_profile = beat_sheet_dict.get("tension_profile") if beat_sheet_dict else {}
            if not isinstance(tension_profile, dict):
                tension_profile = {}
            tension_slots = [
                ("opening_beat_tension",),
                ("inciting_incident_tension",),
                ("development_tension",),
                ("climax_tension",),
                ("resolution_tension", "resolution_or_hook_tension"),
            ]
            tension_values: list[float] = []
            for keys in tension_slots:
                for key in keys:
                    if key in tension_profile:
                        val = tension_profile[key]
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            tension_values.append(val)
                            break

            if not tension_values or all(v == 0 for v in tension_values):
                avg_val = tension_profile.get("chapter_average")
                if (
                    isinstance(avg_val, (int, float))
                    and not isinstance(avg_val, bool)
                    and avg_val != 0
                ):
                    tension_values = [avg_val]
                else:
                    tension_values = []

            if not tension_values:
                role = (beat_sheet_dict.get("structural_role", "") if beat_sheet_dict else "").upper()
                defaults = {
                    "SETUP": [3, 5, 6, 7, 4],
                    "CONFRONTATION": [5, 7, 8, 9, 5],
                    "RESOLUTION": [4, 5, 6, 8, 3],
                    "CLIFFHANGER": [6, 8, 9, 10, 9],
                }
                tension_values = defaults.get(role, [3, 5, 7, 8, 5])

            avg_tension = sum(tension_values) / len(tension_values) if tension_values else 3
            volume, chapter_in_vol = locate_volume(
                (l2_store.read_payload("Story_Graph", conn=conn) or {}).get("volume_structure"),
                seq,
            )
            from ai_novel.memory.tension_tracker import TensionTracker

            tt = TensionTracker(project_id)
            verdict = tt.update(
                avg_tension, chapter_in_vol, volume=volume, conn=conn, chapter_peak=max(tension_values)
            )

            if verdict.get("verdict") == "FORCE_BREATHE":
                quality_gate["breathing_time_required"] = True
                logger.warning(
                    "Tension FORCE_BREATHE — next chapter will be constrained to low tension"
                )
            elif verdict.get("verdict") == "REJECT":
                quality_gate["breathing_time_required"] = True
                logger.warning("Tension REJECT — breathing chapter required but was violated")
            elif verdict.get("verdict") == "WARN" and verdict.get("reason"):
                quality_gate.setdefault("tension_warnings", []).append(verdict["reason"])
        except Exception:
            logger.warning("tension tracking failed for %s", chapter_id, exc_info=True)
            raise

        # Data lifecycle — archive overflowed arrays
        from ai_novel.memory.data_lifecycle import DataLifecycle

        dl = DataLifecycle(project_id)
        cg_data = l2_store.read_payload("Character_Graph", conn=conn)
        if cg_data.get("appearance_log"):
            cg_data["appearance_log"] = dl.archive_if_needed(
                "Character_Graph", "appearance_log", cg_data["appearance_log"], conn=conn
            )
            cg_doc = l2_store.read("Character_Graph", conn=conn)
            if cg_doc:
                cg_doc.payload = cg_data
                l2_store.write(cg_doc, conn=conn)
        tl_data = tl.load(conn=conn)
        if tl_data.get("events"):
            tl_data["events"] = dl.archive_if_needed(
                "Timeline_Engine", "events", tl_data["events"], conn=conn
            )
            tl.save(tl_data, conn=conn)

        # L1 compressor persist
        from ai_novel.memory.l1_compressor import L1Compressor

        L1Compressor(project_id).save(conn=conn)

        # N3 -> Psycho_Matrix
        n3_audit = result.get("n3_character_audit")
        if not isinstance(n3_audit, dict):
            n3_audit = {}
        raw_character_states = n3_audit.get("character_states")
        character_states = (
            {
                char_name: state_data
                for char_name, state_data in raw_character_states.items()
                if isinstance(char_name, str) and isinstance(state_data, dict)
            }
            if isinstance(raw_character_states, dict)
            else {}
        )
        pm = l2_store.read("Psycho_Matrix", conn=conn)
        if pm:
            protagonist = pm.payload.get("protagonist")
            if not isinstance(protagonist, dict):
                protagonist = {}
                pm.payload["protagonist"] = protagonist
            if not protagonist.get("name") and character_states:
                first_name = next(iter(character_states))
                protagonist["name"] = first_name
                protagonist["runtime_state"] = character_states[first_name]
                pm.payload["protagonist"] = protagonist
                logger.info(
                    "Psycho_Matrix protagonist auto-created from Agent 3 runtime: %s", first_name
                )

            supporting = pm.payload.get("supporting")
            if not isinstance(supporting, list):
                supporting = []
            for char_name, state_data in character_states.items():
                found = False
                for char in supporting:
                    if isinstance(char, dict) and char.get("name") == char_name:
                        char["runtime_state"] = state_data
                        found = True
                        break
                if not found and protagonist.get("name") == char_name:
                    protagonist["runtime_state"] = state_data
            pm.updated_by = "final-commit"
            l2_store.write(pm, conn=conn)

        # N3 -> Voice_Fingerprints
        vf = l2_store.read("Voice_Fingerprints", conn=conn)
        if vf:
            updates = vf.payload.get("updates")
            if not isinstance(updates, list):
                updates = []
                vf.payload["updates"] = updates
            for char_name, state_data in character_states.items():
                fp_update = state_data.get("linguistic_fingerprint_update", "")
                if isinstance(fp_update, str) and fp_update:
                    updates.append({"character": char_name, "update": fp_update})
            vf.updated_by = "final-commit"
            l2_store.write(vf, conn=conn)

        # N9 -> Thematic_Anchor
        n9_report = result.get("n9_critic_report")
        if not isinstance(n9_report, dict):
            n9_report = {}
        ta = l2_store.read("Thematic_Anchor", conn=conn)
        if ta:
            re_anchor = n9_report.get("theme_re_anchor", "")
            if re_anchor:
                ta.payload["last_re_anchor"] = re_anchor
            golden_lines = _string_list(n9_report.get("golden_lines"))
            if golden_lines:
                archive = ta.payload.get("golden_lines_archive")
                if not isinstance(archive, list):
                    archive = []
                    ta.payload["golden_lines_archive"] = archive
                archive.extend(golden_lines)
            ta.updated_by = "final-commit"
            l2_store.write(ta, conn=conn)

        # N10 -> Visual_DNA
        n10_output = result.get("n10_cover_output")
        if not isinstance(n10_output, dict):
            n10_output = {}
        vd = l2_store.read("Visual_DNA", conn=conn)
        if vd:
            visual_dna = n10_output.get("visual_style_dna")
            if isinstance(visual_dna, dict) and visual_dna:
                vd.payload.update(visual_dna)
            vd.updated_by = "final-commit"
            l2_store.write(vd, conn=conn)

        # Save chapter row into PostgreSQL
        word_count = len(prose.split())
        beat = result.get("n5_beat_sheet")
        chapter_title = _resolve_chapter_title(beat, chapter_summary, prose, seq)
        published_at = datetime.now(timezone.utc)
        fallbacks_dict = result.get("fallbacks") or {}
        fallback_list = sorted(str(k) for k in fallbacks_dict)
        if fallback_list:
            logger.warning("Chapter %s committed with node fallbacks: %s", chapter_id, fallbacks_dict)
        self._chapters.save(
            ChapterRecord(
                project_id=project_id,
                seq=seq,
                chapter_id=chapter_id,
                title=chapter_title,
                content=prose,
                word_count=word_count,
                status="published",
                fallbacks=fallback_list,
                published_at=published_at,
                created_at=published_at,
            ),
            conn=conn,
        )

        # Update project progress, quality_gate, and optional queue record atomically
        new_progress = dict(manifest.progress)
        new_progress["current_chapter"] = seq
        new_progress["total_published_words"] = int(new_progress.get("total_published_words", 0) or 0) + word_count
        quality_gate["current_chapter_reject_count"] = 0
        new_schedule = dict(manifest.schedule)

        if queue_update is not None:
            next_scheduled_at = as_utc(queue_update["next_scheduled_at"])
            q_seq = int(queue_update.get("chapter_seq", seq))
            q_day = queue_update.get("day")
            self._queue.record_run(
                project_id,
                q_seq,
                next_scheduled_at,
                day=q_day,
                conn=conn,
            )
            new_schedule["next_scheduled_at"] = next_scheduled_at.isoformat()

        updated_manifest = manifest.model_copy(
            update={
                "progress": new_progress,
                "quality_gate": quality_gate,
                "schedule": new_schedule,
            }
        )
        return self._projects.upsert(updated_manifest, conn=conn)

    def run_single_cycle(self) -> dict[str, Any]:
        """Execute one scheduling cycle — delegates to TimeSlottedScheduler."""
        return self._scheduler.run_cycle(self.llm)

    def run_scheduled_projects(self) -> list[dict[str, Any]]:
        """Legacy entry point — runs one scheduling cycle."""
        result = self._scheduler.run_cycle(self.llm)
        return [result] if result.get("project_id") else []

    def _apply_reader_decisions(self, project_id: str, chapter_seq: int, state: ChapterState) -> None:
        """Inject reader vote outcomes into the current chapter's narrative context."""
        if chapter_seq <= 1:
            return
        safe_id = validate_path_segment(project_id, field_name="project_id")
        if self._projects.get(safe_id) is None:
            raise ValueError(f"Project '{safe_id}' not found")
        interact = InteractService()
        reader_context: dict[str, Any] = {}

        for c in interact.store.list_plot_choices(safe_id):
            if c.chapter_seq == chapter_seq - 1 and c.status == "active":
                self._close_choice(interact, c)
        for c in interact.store.list_plot_choices(safe_id):
            if c.chapter_seq == chapter_seq - 1 and c.status == "resolved":
                if c.winner_option_id:
                    winner = next((o for o in c.options if o.option_id == c.winner_option_id), None)
                else:
                    effective, winner_id = self._resolve_plot_choice(c)
                    winner = (
                        next((o for o in c.options if o.option_id == winner_id), None)
                        if effective
                        else None
                    )
                    if not winner and c.options:
                        winner = c.options[0]

                if winner:
                    reader_context["previous_choice"] = {
                        "question": c.question,
                        "winner": winner.title,
                        "hint": winner.hint,
                    }
                break

        try:
            polls = interact.store.list_character_polls(safe_id)
            active_poll = next((p for p in polls if p.status == "active"), None)
            if active_poll and active_poll.candidates:
                ranked = sorted(active_poll.candidates, key=lambda c: c.vote_count, reverse=True)
                top3 = [
                    {"name": c.name, "role": c.role, "votes": c.vote_count}
                    for c in ranked[:3]
                    if c.vote_count > 0
                ]
                if top3:
                    reader_context["character_popularity"] = {"top": top3}
        except Exception:
            logger.warning("loading character popularity failed for %s", safe_id, exc_info=True)

        if not isinstance(state.n4_narrative_decision, dict):
            state.n4_narrative_decision = {}
        if reader_context:
            state.n4_narrative_decision["reader_context"] = reader_context

    def _resolve_plot_choice(self, choice: Any) -> tuple[bool, str | None]:
        """Weighted plot-choice resolution on a single PG connection.

        Only readers with reading_progress >= 3 chapters count; weight is
        min(chapter_seq / 10, 1.0). Requires total weight >= 10 and > 50% share.
        """
        weighted: dict[str, float] = {}
        try:
            safe_id = validate_path_segment(choice.project_id, field_name="project_id")
            with PGPool.connection() as conn:
                proj_row = conn.execute(
                    "SELECT progress FROM projects WHERE project_id = %s",
                    (safe_id,),
                ).fetchone()
                if proj_row is None:
                    published = 0
                else:
                    raw_progress = dict(proj_row["progress"] or {})
                    published = int(raw_progress.get("current_chapter", 0) or 0)

                rows = conn.execute(
                    """
                    SELECT v.option_id, COALESCE(p.chapter_seq, 0) AS chapter_seq
                    FROM plot_votes v
                    LEFT JOIN reading_progress p
                      ON p.user_id = v.user_id AND p.project_id = %s
                    WHERE v.choice_id = %s
                    """,
                    (safe_id, choice.choice_id),
                ).fetchall()
        except Exception:
            logger.exception(
                "weighted vote tally failed for %s; falling back to default option",
                choice.choice_id,
            )
            return False, None

        for row in rows:
            try:
                chapter_seq = int(row["chapter_seq"] or 0)
            except (TypeError, ValueError):
                chapter_seq = 0
            chapter_seq = min(max(chapter_seq, 0), max(published, 0))
            if chapter_seq < 3:
                continue
            weight = min(chapter_seq / 10.0, 1.0)
            weighted[row["option_id"]] = weighted.get(row["option_id"], 0.0) + weight

        total = sum(weighted.values())
        if total < 10:
            return False, None
        winner = max(weighted, key=weighted.get)
        if weighted[winner] / total <= 0.5:
            return False, None
        return True, winner

    def _auto_create_interactions(self, project_id: str, chapter_seq: int, state: ChapterState) -> None:
        """Create a plot choice for a newly committed chapter if its beat sheet asks for one."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        if self._projects.get(safe_id) is None:
            raise ValueError(f"Project '{safe_id}' not found")
        interact = InteractService()
        beat = state.n5_beat_sheet
        if not beat or not beat.has_plot_choice:
            return
        if any(c.chapter_seq == chapter_seq for c in interact.list_plot_choices(safe_id)):
            return

        plot_data = getattr(beat, "plot_choice", {}) or {}
        question = plot_data.get("question") or beat.plot_choice_hint or "What happens next?"
        option_a = plot_data.get("option_a") or "Option A"
        impact_a = plot_data.get("impact_a") or "The story follows option A."
        option_b = plot_data.get("option_b") or "Option B"
        impact_b = plot_data.get("impact_b") or "The story follows option B."

        options = [
            PlotOption(option_id="opt_a", label="Choice A", title=option_a, description="", hint=impact_a),
            PlotOption(option_id="opt_b", label="Choice B", title=option_b, description="", hint=impact_b),
        ]
        chapter_title = _resolve_chapter_title(beat, state.chapter_summary, state.n7_prose, chapter_seq)
        interact.create_plot_choice(
            project_id=safe_id,
            chapter_seq=chapter_seq,
            chapter_title=chapter_title,
            question=question,
            description="",
            options=options,
            deadline=self._next_generation_time(safe_id),
        )

    def _next_generation_time(self, project_id: str) -> datetime:
        """Expected timestamp for the next chapter (used as plot-choice deadline)."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        manifest = self._projects.get(safe_id)
        if manifest is None:
            raise ValueError(f"Project '{safe_id}' not found")
        freq = manifest.schedule.get("frequency_hours", 24)
        window = manifest.schedule.get("preferred_time_window")
        now = datetime.now(timezone.utc)
        local = wall_clock(now, self._scheduler.config.timezone)
        try:
            return as_utc(compute_next_scheduled(local, freq, window))
        except (ValueError, TypeError):
            logger.warning(
                "invalid preferred_time_window %r for %s; treating as no window",
                window, safe_id,
            )
            return as_utc(compute_next_scheduled(local, freq, None))

    def _close_choice(self, interact: InteractService, choice: Any) -> None:
        """Resolve a plot choice by the weighted rule; default to option A when inconclusive."""
        effective, winner_id = self._resolve_plot_choice(choice)
        option_ids = [o.option_id for o in choice.options]
        if not (effective and winner_id in option_ids):
            winner_id = "opt_a" if "opt_a" in option_ids else (option_ids[0] if option_ids else None)
        interact.close_plot_choice(choice.choice_id, winner_option_id=winner_id)

    def _daily_maintenance(self, project_id: str | None = None) -> None:
        """Daily maintenance across PG projects with strict per-project isolation."""
        if project_id is not None:
            safe_id = validate_path_segment(project_id, field_name="project_id")
            manifest = self._projects.get(safe_id)
            if manifest is None:
                raise ValueError(f"Project '{safe_id}' not found")
            targets = [manifest]
        else:
            targets = self._projects.list_all()

        interact = InteractService()
        for manifest in targets:
            pid = manifest.project_id
            try:
                now = datetime.now(timezone.utc)
                for choice in interact.store.list_plot_choices(pid):
                    if choice.status != "active" or choice.deadline is None:
                        continue
                    deadline = choice.deadline
                    if deadline.tzinfo is None:
                        deadline = deadline.replace(tzinfo=timezone.utc)
                    if deadline < now:
                        self._close_choice(interact, choice)

                if manifest.status == "serializing":
                    today = wall_clock(now, self._scheduler.config.timezone)
                    week_label = today.strftime("%Y-W%W")
                    all_polls = interact.store.list_character_polls(pid)
                    if not any(p.week_label == week_label for p in all_polls):
                        self._create_character_poll(pid, week_label, interact)
            except Exception:
                if project_id is not None:
                    raise
                logger.warning("daily maintenance failed for project %s", pid, exc_info=True)

    def _create_character_poll(
        self,
        project_id: str,
        week_label: str,
        interact: InteractService,
        *,
        replace_existing: bool = False,
    ) -> CharacterPoll | None:
        """Read ``Psycho_Matrix`` from PG ``L2Store`` and create this week's character poll.

        Keeps a poll that already exists for ``week_label`` unless ``replace_existing``.
        """
        try:
            safe_id = validate_path_segment(project_id, field_name="project_id")
            payload = L2Store(safe_id).read_payload("Psycho_Matrix")
            candidates: list[CharacterCandidate] = []

            protagonist = payload.get("protagonist")
            if isinstance(protagonist, dict):
                name = protagonist.get("name")
                if isinstance(name, str) and name.strip():
                    role = protagonist.get("role", "Protagonist")
                    if not isinstance(role, str):
                        role = "Protagonist"
                    candidates.append(
                        CharacterCandidate(
                            candidate_id=f"c_{safe_id}_p",
                            name=name,
                            role=role,
                            quote="",
                            avatar_gradient=["#4a4540", "#2c2a26"],
                        )
                    )

            supporting = payload.get("supporting")
            if isinstance(supporting, list):
                for i, char in enumerate(supporting[:4]):
                    if not isinstance(char, dict):
                        continue
                    name = char.get("name")
                    if not isinstance(name, str) or not name.strip():
                        continue
                    role = char.get("role", "")
                    if not isinstance(role, str):
                        role = ""
                    candidates.append(
                        CharacterCandidate(
                            candidate_id=f"c_{safe_id}_{i}",
                            name=name,
                            role=role,
                            quote="",
                            avatar_gradient=["#6b7b6b", "#4a554a"],
                        )
                    )

            if candidates:
                return interact.create_character_poll(
                    project_id=safe_id,
                    week_label=week_label,
                    question="Which character matters most to you this week?",
                    candidates=candidates,
                    once_per_week=not replace_existing,
                )
            return None
        except Exception:
            logger.warning("Failed to create character poll for %s", project_id, exc_info=True)
            return None
