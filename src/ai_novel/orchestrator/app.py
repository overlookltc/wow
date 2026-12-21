import logging
import os
import re
import shutil
import tempfile
logger = logging.getLogger(__name__)
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from ai_novel.models import ProjectManifest, ChapterState, EnhancedDirection, SeedOperation
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.checkpoint import CheckpointManager
from ai_novel.memory.commit_guard import CommitGuard
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.factory.chapter_factory import build_chapter_factory
from ai_novel.factory.quality_gate import (
    N9_LOW_SCORE_LIMIT,
    has_invalid_scores,
    low_scores as _low_scores,
    scores_below_thresholds as _scores_below_thresholds,
)
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler, parse_window
from ai_novel.interact.service import InteractService
from ai_novel.interact.models import PlotOption, CharacterCandidate, CharacterPoll
from ai_novel.utils import (
    atomic_write_json,
    iter_safe_project_dirs,
    load_project_manifest,
    resolve_project_location,
    safe_join,
    validate_path_segment,
)


class ProjectAlreadyExists(Exception):
    """Raised when init is asked to rebuild a project that already has a manifest."""

    def __init__(self, project_id: str):
        self.project_id = project_id
        super().__init__(f"Project '{project_id}' already exists. Refusing to reinitialize.")


# Full graph attempts per chapter (each attempt re-runs N4 with fresh revise budget).
MAX_CHAPTER_ATTEMPTS = 3


def locate_volume(volume_structure: Any, chapter_seq: int) -> tuple[int, int]:
    """Map a global chapter number to (volume, chapter_in_volume).

    Chapters past the planned structure stay in the last volume.
    """
    vols = [v for v in (volume_structure or []) if isinstance(v, dict)]
    vols.sort(key=lambda v: v.get("volume", 0))
    start = 0
    for i, v in enumerate(vols):
        size = int(v.get("chapters", 0) or 0)
        is_last = i == len(vols) - 1
        if chapter_seq <= start + size or is_last:
            return int(v.get("volume", i + 1) or i + 1), chapter_seq - start
        start += size
    return 1, chapter_seq


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def evaluate_attempt(result: dict[str, Any], thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify one graph run: passed, or failed with kind + reviewer + reasons."""
    from ai_novel.agents.nodes import character_veto, veto_reason
    audit = result.get("n3_character_audit")
    if not isinstance(audit, dict):
        audit = {}
    if character_veto(audit):
        # The graph only stops on a veto (a later veto-free N3 run replaces the audit).
        return {"passed": False, "kind": "quality", "reviewer": "N3", "verdict": "Veto",
                "reasons": [f"角色否决: {veto_reason(audit)}"]}
    prose = (result.get("n7_prose") or "").strip()
    if not prose:
        return {"passed": False, "kind": "quality", "reviewer": "N7", "verdict": "Reject",
                "reasons": ["正文为空"]}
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
            return {"passed": False, "kind": "quality", "reviewer": "fallback", "verdict": "Reject",
                    "reasons": [f"节点回退: {nodes}"]}
        return {"passed": True}

    if report.get("review_unavailable"):
        return {"passed": False, "kind": "review_unavailable", "reviewer": reviewer,
                "verdict": verdict, "reasons": [f"{reviewer} 审阅输出无法解析"]}

    reasons: list[str] = []
    if reviewer == "N8":
        for key, label in (("ooc_alert", "人设违例"), ("world_violation_alert", "世界观违例"),
                           ("revision_notes", "修改意见")):
            if report.get(key):
                reasons.append(f"{label}: {report[key]}")
    else:
        if report.get("theme_re_anchor指令"):
            reasons.append(f"主题重锚: {report['theme_re_anchor指令']}")
    low = _low_scores(report)
    if low:
        reasons.append("低分项: " + ", ".join(low))
    below = _scores_below_thresholds(report, thresholds)
    if below:
        reasons.append("低于阈值: " + ", ".join(below))
    return {"passed": False, "kind": "quality", "reviewer": reviewer,
            "verdict": verdict, "reasons": reasons}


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
    return f"第 {seq} 章"


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in items if not (x in seen or seen.add(x))]


class NovelOrchestrator:
    def __init__(self, workspace_root: Path | str, llm: Any):
        self.workspace = Path(workspace_root)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self._scheduler = TimeSlottedScheduler(self.workspace)

    def _project_dir(self, project_id: str) -> Path:
        """Resolve a project directory safely, rejecting traversal/absolute/symlink escapes."""
        try:
            validate_path_segment(project_id, field_name="project_id")
            raw_path = self.workspace / project_id
            if raw_path.is_symlink():
                raise ValueError(f"symlink project directory is not allowed: {project_id}")
            return safe_join(self.workspace, project_id)
        except ValueError as exc:
            raise ValueError(f"invalid project_id {project_id!r}: {exc}") from exc

    def init_project(self, direction: str | EnhancedDirection) -> str:
        if isinstance(direction, EnhancedDirection):
            direction_str = direction.to_direction_string()
            project_id = direction.to_project_id()
        else:
            direction_str = direction
            project_id = re.sub(r"[^\w\u4e00-\u9fff-]", "_", direction_str.strip())[:40].strip("_") or "untitled"
        project_id = project_id.replace(" ", "_").lower()
        project_dir = self._project_dir(project_id)
        manifest_path = project_dir / "manifest.json"
        if manifest_path.exists() or manifest_path.is_symlink():
            raise ProjectAlreadyExists(project_id)
        created_here = not project_dir.exists()
        project_dir.mkdir(parents=True, exist_ok=True)

        from ai_novel.orchestrator.init_phase import InitPhaseRunner

        runner = InitPhaseRunner(project_dir, self.llm)
        try:
            runner.run(direction)

            # Backfill manifest from L2 data
            genre_data = runner.l2.read_payload("Genre_Engine")
            genre_data = genre_data if isinstance(genre_data, dict) else {}
            title_candidates = [
                item.strip()
                for item in (genre_data.get("title_candidates") or [])
                if isinstance(item, str) and item.strip()
            ] if isinstance(genre_data.get("title_candidates"), list) else []
            novel_title = title_candidates[0] if title_candidates else direction_str
            raw_genre = genre_data.get("genre")
            genre_name = raw_genre if isinstance(raw_genre, str) and raw_genre else "pending_proposal"
            raw_logline = genre_data.get("logline")
            synopsis = raw_logline[:200] if isinstance(raw_logline, str) else ""
            raw_tropes = genre_data.get("tropes")
            tags = _string_list(raw_tropes)[:5]
            manifest = ProjectManifest(
                project_id=project_id,
                status="init",
                title=novel_title,
                genre=genre_name,
                synopsis=synopsis,
                tags=tags,
                created_at=datetime.now(timezone.utc),
            )
            self._write_manifest(project_dir, manifest)
            return project_id
        except BaseException:
            # Don't leave a half-initialized project directory behind.
            if created_here:
                shutil.rmtree(project_dir, ignore_errors=True)
            raise

    def confirm_project(
        self,
        project_id: str,
        preferred_time_window: str | None = None,
        max_chapters_per_day: int = 1,
        force: bool = False,
    ) -> dict[str, Any]:
        """Confirm a project and start serialization.

        Args:
            project_id: Project directory name.
            preferred_time_window: e.g. '02:00-06:00', or None for no window.
            max_chapters_per_day: Daily chapter limit.
            force: Skip window conflict detection.

        Returns:
            dict with keys: status, conflicts (if any), suggestions (if any)
        """
        try:
            project_dir = self._project_dir(project_id)
        except ValueError as e:
            return {"status": "error", "message": str(e)}
        self._scheduler.ensure_config_file()
        if max_chapters_per_day < 1:
            return {"status": "error", "message": "max_chapters_per_day must be at least 1"}
        if preferred_time_window == "":
            preferred_time_window = None
        if preferred_time_window:
            try:
                parse_window(preferred_time_window)
            except (ValueError, TypeError) as e:
                return {"status": "error", "message": str(e)}

        from filelock import FileLock, Timeout

        lock = FileLock(str(self._scheduler._lock_path))
        try:
            lock.acquire(timeout=self._scheduler.config.lock_timeout_seconds)
        except Timeout:
            return {"status": "locked", "message": "Another cycle is running"}
        try:
            manifest_path = project_dir / "manifest.json"
            if manifest_path.is_symlink():
                return {"status": "error", "message": f"Invalid manifest for project {project_id}"}
            if not manifest_path.exists():
                return {"status": "error", "message": f"Project {project_id} not found"}
            try:
                manifest = self._load_manifest(project_dir)
            except ValueError as exc:
                return {"status": "error", "message": str(exc)}

            now = datetime.now(timezone.utc)

            # conflict detection
            if preferred_time_window and not force:
                try:
                    conflicts = self._scheduler.detect_conflicts(project_id, preferred_time_window)
                except ValueError as e:
                    return {"status": "error", "message": str(e)}
                if conflicts:
                    suggestions = self._scheduler.suggest_alternatives()
                    return {
                        "status": "conflict",
                        "conflicts": conflicts,
                        "suggestions": suggestions,
                        "message": "Time window conflict detected. Use --force to override.",
                    }

            # Register the queue row before advertising serializing, so a crash
            # cannot leave a live project with no publishing_queue entry.
            from ai_novel.db.queue_repo import QueueRepository
            novel_db = project_dir / "novel.db"
            repo = QueueRepository(novel_db)
            repo.upsert(project_id, now)

            manifest.status = "serializing"
            manifest.confirmed_at = now
            manifest.schedule = {
                "frequency_hours": 24,
                "preferred_time_window": preferred_time_window,
                "max_chapters_per_day": max_chapters_per_day,
                "next_scheduled_at": (now + timedelta(hours=24)).isoformat(),
            }
            self._write_manifest(project_dir, manifest)
        finally:
            lock.release()

        return {"status": "confirmed", "project_id": project_id}

    def config_project(
        self,
        project_id: str,
        preferred_time_window: str | None = None,
        max_chapters_per_day: int | None = None,
        title: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Update project configuration.

        Args:
            project_id: Project to configure.
            preferred_time_window: New window (None = keep current, '' = remove window).
            max_chapters_per_day: New daily limit (None = keep current).
            title: New novel title (None = keep current).
            force: Skip conflict detection.

        Returns:
            dict with status and optional conflict info.
        """
        try:
            project_dir = self._project_dir(project_id)
        except ValueError as e:
            return {"status": "error", "message": str(e)}
        self._scheduler.ensure_config_file()

        # Explicitly supplied invalid values are rejected before waiting on the
        # scheduler lock, so a running cycle cannot mask them as "locked".
        if max_chapters_per_day is not None and max_chapters_per_day < 1:
            return {"status": "error", "message": "max_chapters_per_day must be at least 1"}
        if preferred_time_window is not None and preferred_time_window != "":
            try:
                parse_window(preferred_time_window)
            except (ValueError, TypeError) as e:
                return {"status": "error", "message": str(e)}

        manifest_path = project_dir / "manifest.json"
        if manifest_path.is_symlink():
            return {"status": "error", "message": f"Invalid manifest for project {project_id}"}
        if not manifest_path.exists():
            return {"status": "error", "message": f"Project {project_id} not found"}
        # Pre-lock read preserves the original existence/readability check; all
        # schedule defaults and validation are derived again under the lock.
        try:
            self._load_manifest(project_dir)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}

        from filelock import FileLock, Timeout

        lock = FileLock(str(self._scheduler._lock_path))
        try:
            lock.acquire(timeout=self._scheduler.config.lock_timeout_seconds)
        except Timeout:
            return {"status": "locked", "message": "Another cycle is running"}
        try:
            try:
                manifest = self._load_manifest(project_dir)
            except ValueError as exc:
                return {"status": "error", "message": str(exc)}

            if max_chapters_per_day is not None and max_chapters_per_day < 1:
                return {"status": "error", "message": "max_chapters_per_day must be at least 1"}

            if preferred_time_window == "":
                new_window = None
            elif preferred_time_window is None:
                new_window = manifest.schedule.get("preferred_time_window")
            else:
                new_window = preferred_time_window

            if max_chapters_per_day is None:
                new_max = manifest.schedule.get("max_chapters_per_day", 1)
            else:
                new_max = max_chapters_per_day

            if new_window:
                try:
                    parse_window(new_window)
                except (ValueError, TypeError) as e:
                    return {"status": "error", "message": str(e)}

            # conflict detection under lock against live state
            if new_window and not force:
                try:
                    conflicts = self._scheduler.detect_conflicts(project_id, new_window)
                except ValueError as e:
                    return {"status": "error", "message": str(e)}
                if conflicts:
                    suggestions = self._scheduler.suggest_alternatives()
                    return {
                        "status": "conflict",
                        "conflicts": conflicts,
                        "suggestions": suggestions,
                        "message": "Time window conflict detected. Use --force to override.",
                    }

            manifest.schedule["preferred_time_window"] = new_window
            manifest.schedule["max_chapters_per_day"] = new_max
            if title is not None:
                manifest.title = title
            self._write_manifest(project_dir, manifest)
        finally:
            lock.release()

        return {"status": "configured", "project_id": project_id}

    def run_chapter_for_project(self, project_id: str, chapter_seq: int) -> dict[str, Any]:
        project_dir = self._project_dir(project_id)
        manifest = self._load_manifest(project_dir)
        if manifest.status not in ("serializing", "suspended"):
            raise ValueError(f"Project '{project_id}' is not serializing.")
        expected = int(manifest.progress.get("current_chapter", 0) or 0) + 1
        if chapter_seq != expected:
            raise ValueError(
                f"chapter_seq {chapter_seq} is not the next chapter ({expected})"
            )
        cp = CheckpointManager(project_dir)
        cp.recover_interrupted()
        committed = int(self._load_manifest(project_dir).progress.get("current_chapter", 0) or 0)
        recovered = CommitGuard(project_dir).recover(committed)
        if recovered:
            logger.warning("Resolved interrupted commit in %s: %s", project_id, recovered)
        l2_store = L2Store(project_dir)
        l1_buffer = L1Buffer(project_dir)
        l3_builder = L3Builder(project_dir)
        cp.save(chapter_seq)
        graph = build_chapter_factory(self.llm, l2_store, l1_buffer, l3_builder)

        manifest = self._load_manifest(project_dir)
        # Standing constraints for this chapter (seed alerts, POV, breathing ...).
        revise_notes: list[str] = []
        result: dict[str, Any] = {}

        # Pre-loop: convergence + seed health check (Wave 2)
        try:
            sg = l2_store.read_payload("Story_Graph")
            from ai_novel.memory.seed_manager import SeedManager
            sm = SeedManager(sg.get("seed_pool", {}))
            if not sm.convergence_protocol.per_volume_gates:
                # Projects initialized before gates existed: derive them on the fly.
                from ai_novel.memory.seed_manager import build_volume_gates
                sm.convergence_protocol.per_volume_gates = build_volume_gates(sg.get("volume_structure"))
            sm.compute_health(chapter_seq)
            alerts = sm.health.alerts
            if alerts:
                for alert in alerts[:3]:
                    revise_notes.append(f"SeedAlert: {alert.get('seed_id', '')} — {alert.get('reason', '')} — {alert.get('action', '')}")

            vol, chapter_in_vol = locate_volume(sg.get("volume_structure"), chapter_seq)

            convergence_result = sm.convergence_check(vol, chapter_in_vol)
            if convergence_result.get("gate") == "FAIL":
                revise_notes.append(f"CONVERGENCE FAIL: {convergence_result.get('message', '')}")
            elif convergence_result.get("gate") == "WARN":
                revise_notes.append(f"CONVERGENCE WARN: {convergence_result.get('message', '')}")

        except Exception:
            logger.warning("seed health / convergence check failed for %s ch%s", project_id, chapter_seq, exc_info=True)

        # Pre-loop: POV balance check (Wave 3)
        try:
            from ai_novel.memory.pov_registry import POVRegistry
            pov_reg = POVRegistry(project_dir)
            balance = pov_reg.balance_check()
            if balance.get("hard_constraint_triggered"):
                rules = pov_reg.get_balance_rules()
                if balance.get("protag_ratio", 1.0) < rules.protagonist_min_ratio:
                    revise_notes.append("HARD CONSTRAINT: protagonist POV required — protagonist ratio below minimum")
                else:
                    revise_notes.append(
                        f"HARD CONSTRAINT: protagonist POV required — {balance.get('consecutive_non_protag', 0)} "
                        f"consecutive non-protagonist chapters (limit {rules.max_consecutive_non_protag})"
                    )
        except Exception:
            logger.warning("POV balance check failed for %s ch%s", project_id, chapter_seq, exc_info=True)

        # Pre-loop: breathing time enforcement (Wave 4)
        # The flag is consumed (cleared) in final_commit once this chapter is
        # actually committed, so a suspended/failed attempt keeps the requirement.
        if manifest.quality_gate.get("breathing_time_required"):
            revise_notes.append("BREATHING CHAPTER REQUIRED: tension must be <3, no new crises, focus on character reflection and bonding")

        failures: list[dict[str, Any]] = []
        for attempt in range(MAX_CHAPTER_ATTEMPTS):
            # Only the most recent failure feeds the next attempt, so notes don't snowball.
            feedback = [f"上一轮被 {failures[-1]['reviewer']} 否决（{failures[-1]['verdict']}）— {r}"
                        for r in failures[-1]["reasons"]] if failures else []
            config = {"configurable": {"thread_id": f"{project_id}-ch{chapter_seq}-a{attempt}"}}
            state = ChapterState(
                project_id=project_id,
                chapter_seq=chapter_seq,
                l2_snapshot_path=str(cp.checkpoint_dir / f"ch{chapter_seq:03d}"),
                reject_count=attempt,
                revise_loop_count=0,
                revise_notes=_dedupe(revise_notes + feedback),
            )
            self._apply_reader_decisions(project_id, chapter_seq, state)
            result = graph.invoke(state, config=config)  # type: ignore[arg-type]

            thresholds = L2Store(project_dir).read_payload("QA_Thresholds")
            outcome = evaluate_attempt(result, thresholds=thresholds or None)
            if outcome["passed"]:
                current = self._load_manifest(project_dir)
                if current.status == "suspended":
                    current.status = "serializing"
                    self._write_manifest(project_dir, current)
                return result
            failures.append({"attempt": attempt + 1, **{k: v for k, v in outcome.items() if k != "passed"}})
            logger.warning("Chapter %s attempt %d/%d failed (%s by %s): %s", chapter_seq, attempt + 1,
                           MAX_CHAPTER_ATTEMPTS, outcome["kind"], outcome["reviewer"], outcome["reasons"])
            cp.restore(chapter_seq)

        # Circuit breaker: every attempt failed — suspend and record why.
        kinds = {f["kind"] for f in failures}
        manifest = self._load_manifest(project_dir)
        manifest.status = "suspended"
        manifest.quality_gate["circuit_breaker_triggered_at_chapter"] = chapter_seq
        manifest.quality_gate["last_reject_count"] = len(failures)
        manifest.quality_gate["last_failure_kind"] = kinds.pop() if len(kinds) == 1 else "mixed"
        manifest.quality_gate["failed_attempts"] = failures
        self._write_manifest(project_dir, manifest)
        return result

    def record_manual_chapter(self, project_id: str) -> None:
        """Keep the scheduler queue aligned after a CLI continue/run commit."""
        from ai_novel.db.queue_repo import QueueRepository
        from ai_novel.orchestrator.scheduler import (
            as_utc,
            compute_next_scheduled,
            wall_clock,
        )

        project_dir = self._project_dir(project_id)
        manifest = self._load_manifest(project_dir)
        current = int(manifest.progress.get("current_chapter", 0) or 0)
        repo = QueueRepository(project_dir / "novel.db")
        now = datetime.now(timezone.utc)
        if repo.get(project_id) is None:
            repo.upsert(project_id, now)
        local = wall_clock(now, self._scheduler.config.timezone)
        freq = manifest.schedule.get("frequency_hours", 24)
        window = manifest.schedule.get("preferred_time_window")
        try:
            next_at = as_utc(compute_next_scheduled(local, freq, window))
        except (ValueError, TypeError):
            logger.warning(
                "invalid preferred_time_window %r for %s; scheduling without window",
                window, project_id,
            )
            next_at = as_utc(compute_next_scheduled(local, freq, None))
        repo.record_run(project_id, current, next_at, day=local.date().isoformat())
        manifest.schedule["next_scheduled_at"] = next_at.isoformat()
        self._write_manifest(project_dir, manifest)

    def final_commit(self, project_id: str, result: dict[str, Any]) -> None:
        """Commit a generated chapter all-or-nothing.

        Memory writes + chapter file + manifest happen under a CommitGuard: any
        exception rolls them back, and a crash is resolved by the next run's
        recover(). Steps after the manifest (the commit point) are best-effort.
        """
        project_dir = self._project_dir(project_id)
        manifest = self._load_manifest(project_dir)
        if manifest.status != "serializing":
            raise ValueError(
                f"Project '{project_id}' is not serializing (status={manifest.status}); cannot commit."
            )
        committed = int(manifest.progress.get("current_chapter", 0) or 0)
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
        prose = result.get("n7_prose")
        if not isinstance(prose, str) or not prose.strip():
            raise ValueError("Cannot commit a chapter with empty prose.")
        guard = CommitGuard(project_dir)
        guard.recover(committed)
        guard.begin(expected_seq)
        try:
            manifest = self._commit_chapter(project_id, result)
        except Exception:
            guard.rollback()
            raise
        guard.complete()

        # Post-commit, best-effort: the chapter is already published.
        seq = manifest.progress.get("current_chapter", 0)
        try:
            chapter_state = ChapterState(project_id=project_id, chapter_seq=seq,
                                         n5_beat_sheet=result.get("n5_beat_sheet"))
            self._auto_create_interactions(project_id, seq, chapter_state)
        except Exception:
            logger.exception("Creating reader interactions failed for %s chapter %s", project_id, seq)

    @staticmethod
    def _load_manifest(project_dir: Path) -> ProjectManifest:
        return load_project_manifest(project_dir)

    @staticmethod
    def _write_manifest(project_dir: Path, manifest: ProjectManifest) -> None:
        path = project_dir / "manifest.json"
        atomic_write_json(path, manifest.model_dump(mode="json"), indent=2, ensure_ascii=False)

    def _commit_chapter(self, project_id: str, result: dict[str, Any]) -> ProjectManifest:
        project_dir = self._project_dir(project_id)
        l2_store = L2Store(project_dir)
        l1_buffer = L1Buffer(project_dir)
        l3_builder = L3Builder(project_dir)

        beat_sheet = result.get("n5_beat_sheet")
        beat_sheet_dict = beat_sheet.model_dump() if beat_sheet else {}
        if not isinstance(beat_sheet_dict, dict):
            beat_sheet_dict = {}
        state_deltas = beat_sheet_dict.get("state_deltas")
        if not isinstance(state_deltas, dict):
            state_deltas = {}
        prose = result.get("n7_prose", "")
        # Compute chapter_id from manifest for consistent CH_NNN format
        manifest = self._load_manifest(project_dir)
        seq = manifest.progress.get("current_chapter", 0) + 1
        chapter_id = f"CH_{seq:03d}"
        if beat_sheet_dict:
            beat_sheet_dict["chapter_id"] = chapter_id
        # This chapter satisfied any pending breathing requirement; the tension
        # check below re-arms it for the next chapter if needed.
        manifest.quality_gate.pop("breathing_time_required", None)

        # Update L1
        l1_buffer.append_beat_sheet(chapter_id, beat_sheet_dict, state_deltas)
        l1_buffer.append_event(f"[Event]: Generated {chapter_id}")
        l1_buffer.append_prose(chapter_id, prose[:1300])

        # Update L1: chapter summary (Phase 1 — feeds into L1 compression + L3 indexing)
        chapter_summary = result.get("chapter_summary")
        if chapter_summary is not None:
            chapter_summary.chapter_id = chapter_id
            l1_buffer.append_chapter_summary(chapter_summary)
        else:
            # Phase A fallback: auto-derive from beat_sheet + Agent 3 data
            from ai_novel.memory.chapter_summary_deriver import derive_chapter_summary
            chapter_summary = derive_chapter_summary(
                beat_sheet_dict,
                result.get("n3_character_audit"),
                chapter_id,
                beat_sheet_dict.get("chapter_title", "") if beat_sheet_dict else "",
            )
            if chapter_summary is not None:
                l1_buffer.append_chapter_summary(chapter_summary)
                logger.info("Chapter %s summary auto-derived from beat_sheet (Agent 7 [SUMMARY_JSON] was absent)", chapter_id)
            else:
                logger.warning("Chapter %s has no chapter_summary — Character_Graph, Timeline, and L3 event indexing will be skipped", chapter_id)

        # L3 semantic indexing (Phase 2)
        l3_builder.index_chapter(chapter_id, prose)

        # Character_Graph update from chapter summary (Phase 3)
        resolved_char_ids: dict[int, str] = {}
        try:
            if chapter_summary is not None:
                from ai_novel.memory.character_graph import CharacterGraph
                from ai_novel.memory.graph_validator import GraphValidator
                cg_doc = l2_store.read("Character_Graph")
                cg = CharacterGraph(cg_doc.payload if cg_doc else {})

                def _ensure_character(raw_id: str, char_type: str = "supporting", tier: str = "B"):
                    raw = raw_id.strip()
                    node = cg.get_node(raw) or cg.find_node_by_name(raw)
                    created = node is None
                    if created:
                        cid = raw if raw.startswith(("PROTAG", "CHAR_")) else cg.allocate_char_id()
                        node = cg.get_or_create_node(cid, name=raw, char_type=char_type, tier=tier)
                    return node, created

                # Auto-register new characters from Agent 3 detection first so
                # relationship targets can resolve to their real char_ids.
                n3_audit = result.get("n3_character_audit")
                if not isinstance(n3_audit, dict):
                    n3_audit = {}
                new_chars = n3_audit.get("new_characters_detected", [])
                if not isinstance(new_chars, list):
                    new_chars = []
                for nc in new_chars:
                    if isinstance(nc, dict) and nc.get("name"):
                        raw_name = nc["name"]
                        if not isinstance(raw_name, str) or not raw_name.strip():
                            continue
                        if cg.find_node_by_name(raw_name) is not None:
                            # Already registered (earlier chapter or init) — not actually new.
                            continue
                        cid = cg.allocate_char_id()
                        role = nc.get("role", "cameo")
                        tier = {"core_supporting": "A", "supporting": "B", "recurring": "B", "cameo": "C"}.get(role, "C")
                        cg.get_or_create_node(cid, name=raw_name, char_type=role, tier=tier)
                        cg.add_appearance(cid, chapter_id, role=role, key_action=f"初次登场: {nc.get('relationship_to_protagonist', '')}")
                        logger.info("Auto-registered new character: %s (tier=%s, role=%s)", raw_name, tier, role)

                for delta in chapter_summary.state_changes.character_deltas:
                    node, _ = _ensure_character(delta.id)
                    resolved_char_ids[id(delta)] = node.char_id
                    cg.add_appearance(node.char_id, chapter_id, role=node.type or "supporting", key_action=delta.arc_stage_progress or "")
                    if delta.location_change:
                        parts = delta.location_change.split("→")
                        node.location = {"current": parts[-1].strip() if len(parts) > 1 else delta.location_change, "previous": parts[0].strip() if len(parts) > 1 else ""}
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
                                        item.char_id == target_node.char_id and item.chapter == chapter_id
                                        for item in cg.appearance_log
                                    )
                                    if not already_logged:
                                        cg.add_appearance(
                                            target_node.char_id,
                                            chapter_id,
                                            role=target_node.type or "supporting",
                                            key_action=f"关系变更: {node.name}→{target_node.name} ({new_rel})",
                                        )
                                cg.add_edge(node.char_id, target_node.char_id, relation_type=new_rel)
                cg.update_metrics()
                validator = GraphValidator(cg)
                orphan_alerts = validator.check_orphan_nodes()
                if orphan_alerts:
                    logger.warning("Orphan character nodes: %s", orphan_alerts)
                cg_doc_new = l2_store.read("Character_Graph")
                if cg_doc_new:
                    cg_doc_new.payload = cg.to_payload()
                    cg_doc_new.updated_by = "final-commit"
                    l2_store.write(cg_doc_new)
        except Exception:
            logger.exception("Character_Graph update failed for %s", chapter_id)
            raise

        # Update L2 from state_deltas
        actors_delta = state_deltas.get("actors")
        if isinstance(actors_delta, dict):
            for actor_id, delta in actors_delta.items():
                if not isinstance(actor_id, str) or not isinstance(delta, dict):
                    continue
                pm = l2_store.read("Psycho_Matrix")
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
                    l2_store.write(pm)

        locations_delta = state_deltas.get("locations")
        if isinstance(locations_delta, dict):
            for loc_id, delta in locations_delta.items():
                if not isinstance(loc_id, str) or not isinstance(delta, dict):
                    continue
                wc = l2_store.read("World_Codex")
                if wc:
                    active_locations = wc.payload.get("active_locations")
                    if not isinstance(active_locations, list):
                        active_locations = []
                    for loc in active_locations:
                        if isinstance(loc, dict) and loc.get("loc_id") == loc_id:
                            loc.update(delta)
                    wc.updated_by = "final-commit"
                    l2_store.write(wc)

        # N4 -> Story_Graph: seed state machine (Phase 4)
        from ai_novel.memory.seed_manager import SeedManager
        raw_n4_decision = result.get("n4_narrative_decision")
        n4_decision = raw_n4_decision if isinstance(raw_n4_decision, dict) else {}
        sg = l2_store.read("Story_Graph")
        if sg:
            seed_pool_data = sg.payload.get("seed_pool", {})
            sm = SeedManager(seed_pool_data)

            touched_seed_ids: set[str] = set()
            seed_ops = n4_decision.get("seed_operations")
            if isinstance(seed_ops, list) and seed_ops:
                touched_seed_ids.update(
                    str(op.get("seed_id", ""))
                    for op in seed_ops
                    if isinstance(op, dict) and op.get("seed_id")
                )
                sm.apply_operations(seed_ops, chapter_id)

            # Fallback: legacy seeds_to_plant/to_resolve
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
                    if s.title == seed_title and s.status != "resolved":
                        sm.apply_operation(SeedOperation(
                            seed_id=s.seed_id, new_status="resolved",
                            reason=f"Legacy resolve: {seed_title}", chapter=chapter_id,
                        ))
                        break

            sm.increment_dormancy(exclude_ids=touched_seed_ids)
            sm.compute_health(seq)
            sg.payload["seed_pool"] = sm.to_payload()
            sg.updated_by = "final-commit"
            l2_store.write(sg)

        # Timeline_Engine: record chapter events + store snapshot (Phase 5)
        chapter_event_ids: list[str] = []
        try:
            from ai_novel.memory.timeline_engine import TimelineEngine
            tl = TimelineEngine(project_dir)
            if chapter_summary:
                for evt in chapter_summary.key_events:
                    event_id = tl.add_event(
                        chapter=chapter_id,
                        event_type=evt.event_type,
                        description=evt.outcome,
                        characters=evt.characters_involved,
                        location=evt.location,
                    )
                    chapter_event_ids.append(event_id)
                char_states = {}
                for delta in chapter_summary.state_changes.character_deltas:
                    cid = resolved_char_ids.get(id(delta))
                    if cid is None:
                        node = cg.get_node(delta.id) or cg.find_node_by_name(delta.id)
                        cid = node.char_id if node is not None else delta.id
                    state_entry: dict[str, Any] = {"arc_stage_progress": delta.arc_stage_progress}
                    if delta.stress_level is not None:
                        state_entry["stress_level"] = delta.stress_level
                    if delta.moral_position is not None:
                        state_entry["moral_position"] = delta.moral_position
                    if delta.location_change:
                        parts = delta.location_change.split("→")
                        state_entry["location"] = parts[-1].strip() if len(parts) > 1 else delta.location_change
                    char_states[cid] = state_entry
                tl.store_snapshot(chapter_id, "", char_states, {}, [])

                # Register flashback if present (Wave 5)
                pov_decision_for_fb = n4_decision.get("pov_decision")
                if not isinstance(pov_decision_for_fb, dict):
                    pov_decision_for_fb = {}
                fb = pov_decision_for_fb.get("flashback_annotation") or n4_decision.get("flashback_annotation")
                if not isinstance(fb, dict):
                    fb = {}
                fb_flag = pov_decision_for_fb.get("flashback_enabled") or n4_decision.get("flashback_enabled")
                if isinstance(fb_flag, str):
                    fb_flag = fb_flag.strip().lower() in ("true", "yes", "1")
                if fb.get("enabled") or fb_flag is True:
                    tl.add_flashback(
                        present_chapter=chapter_id,
                        story_time=fb.get("story_time", ""),
                        pov_character=fb.get("pov_character", "PROTAG"),
                        trigger=fb.get("trigger", ""),
                        duration=fb.get("flashback_type", "partial_scene"),
                        key_revelation=fb.get("key_revelation", ""),
                    )
        except Exception:
            logger.exception("Timeline_Engine update failed for %s", chapter_id)
            raise

        # POV_Registry: record chapter assignment (Phase 5)
        try:
            from ai_novel.memory.pov_registry import POVRegistry
            pov_reg = POVRegistry(project_dir)
            pov_decision = n4_decision.get("pov_decision")
            if not isinstance(pov_decision, dict):
                pov_decision = {}
            selected_pov = pov_decision.get("selected_pov") or "PROTAG"
            if not isinstance(selected_pov, str) or not selected_pov.strip():
                selected_pov = "PROTAG"
            distance = pov_decision.get("narrative_distance")
            if not isinstance(distance, str) or not distance.strip():
                distance = "close"
            existing_pov = pov_reg.load()
            registered_ids = {
                pc.get("char_id")
                for pc in existing_pov.get("pov_characters", [])
                if isinstance(pc, dict)
            }
            if selected_pov not in registered_ids:
                pov_reg.register_pov(selected_pov, chapter_id, distance=distance)
            pov_reg.assign_chapter(chapter_id, selected_pov, distance=distance)

            # Update POV knowledge_model from chapter revelations
            if chapter_summary:
                pov_data = pov_reg.load()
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
                pov_reg.save(pov_data)
        except Exception:
            logger.exception("POV_Registry update failed for %s", chapter_id)
            raise

        # Tension tracking (Phase 6)
        try:
            beat_sheet_data = beat_sheet_dict if beat_sheet_dict else {}
            tension_profile = beat_sheet_data.get("tension_profile")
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

            # Fallback: derive from structural_role if profile absent
            if not tension_values:
                role = beat_sheet_data.get("structural_role", "").upper()
                defaults = {
                    "SETUP": [3, 5, 6, 7, 4],
                    "CONFRONTATION": [5, 7, 8, 9, 5],
                    "RESOLUTION": [4, 5, 6, 8, 3],
                    "CLIFFHANGER": [6, 8, 9, 10, 9],
                }
                tension_values = defaults.get(role, [3, 5, 7, 8, 5])

            avg_tension = sum(tension_values) / len(tension_values) if tension_values else 3
            volume, chapter_in_vol = locate_volume(
                (l2_store.read_payload("Story_Graph") or {}).get("volume_structure"),
                seq,
            )
            from ai_novel.memory.tension_tracker import TensionTracker
            tt = TensionTracker(project_dir)
            verdict = tt.update(avg_tension, chapter_in_vol, volume=volume)

            # Enforce breathing time for next chapter
            if verdict.get("verdict") == "FORCE_BREATHE":
                manifest.quality_gate["breathing_time_required"] = True
                logger.warning("Tension FORCE_BREATHE — next chapter will be constrained to low tension")
            elif verdict.get("verdict") == "REJECT":
                manifest.quality_gate["breathing_time_required"] = True
                logger.warning("Tension REJECT — breathing chapter required but was violated")
            elif verdict.get("verdict") == "WARN" and verdict.get("reason"):
                manifest.quality_gate.setdefault("tension_warnings", []).append(verdict["reason"])
        except Exception:
            logger.warning("tension tracking failed for %s", chapter_id, exc_info=True)
            raise

        # Data lifecycle — archive overflowed arrays (Phase 6)
        from ai_novel.memory.data_lifecycle import DataLifecycle
        dl = DataLifecycle(project_dir)
        cg_data = l2_store.read_payload("Character_Graph")
        if cg_data.get("appearance_log"):
            cg_data["appearance_log"] = dl.archive_if_needed("Character_Graph", "appearance_log", cg_data["appearance_log"])
            cg_doc = l2_store.read("Character_Graph")
            if cg_doc:
                cg_doc.payload = cg_data
                l2_store.write(cg_doc)
        tl_data = TimelineEngine(project_dir).load()
        if tl_data.get("events"):
            tl_data["events"] = dl.archive_if_needed("Timeline_Engine", "events", tl_data["events"])
            TimelineEngine(project_dir).save(tl_data)

        # L1 compressor persist (Wave 6)
        from ai_novel.memory.l1_compressor import L1Compressor
        L1Compressor(project_dir).save()

        # N3 -> Psycho_Matrix: character_states to runtime_state
        n3_audit = result.get("n3_character_audit")
        if not isinstance(n3_audit, dict):
            n3_audit = {}
        raw_character_states = n3_audit.get("character_states")
        character_states = {
            char_name: state_data
            for char_name, state_data in raw_character_states.items()
            if isinstance(char_name, str) and isinstance(state_data, dict)
        } if isinstance(raw_character_states, dict) else {}
        pm = l2_store.read("Psycho_Matrix")
        if pm:
            protagonist = pm.payload.get("protagonist")
            if not isinstance(protagonist, dict):
                protagonist = {}
                pm.payload["protagonist"] = protagonist
            # Auto-create protagonist from first character_state if init was empty
            if not protagonist.get("name") and character_states:
                first_name = next(iter(character_states))
                protagonist["name"] = first_name
                protagonist["runtime_state"] = character_states[first_name]
                pm.payload["protagonist"] = protagonist
                logger.info("Psycho_Matrix protagonist auto-created from Agent 3 runtime: %s", first_name)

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
            l2_store.write(pm)

        # N3 -> Voice_Fingerprints: accumulate updates from character_states
        vf = l2_store.read("Voice_Fingerprints")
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
            l2_store.write(vf)

        # N9 -> Thematic_Anchor
        n9_report = result.get("n9_critic_report")
        if not isinstance(n9_report, dict):
            n9_report = {}
        ta = l2_store.read("Thematic_Anchor")
        if ta:
            re_anchor = n9_report.get("theme_re_anchor指令", "")
            if re_anchor:
                ta.payload["last_re_anchor指令"] = re_anchor
            golden_lines = _string_list(n9_report.get("golden_lines"))
            if golden_lines:
                archive = ta.payload.get("golden_lines_archive")
                if not isinstance(archive, list):
                    archive = []
                    ta.payload["golden_lines_archive"] = archive
                archive.extend(golden_lines)
            ta.updated_by = "final-commit"
            l2_store.write(ta)

        # N10 -> Visual_DNA
        n10_output = result.get("n10_cover_output")
        if not isinstance(n10_output, dict):
            n10_output = {}
        vd = l2_store.read("Visual_DNA")
        if vd:
            visual_dna = n10_output.get("visual_style_dna")
            if isinstance(visual_dna, dict) and visual_dna:
                vd.payload.update(visual_dna)
            vd.updated_by = "final-commit"
            l2_store.write(vd)

        # Write chapter file
        chapters_dir = project_dir / "chapters"
        chapters_dir.mkdir(parents=True, exist_ok=True)
        md_path = chapters_dir / f"{chapter_id}.md"
        word_count = len(prose)
        beat = result.get("n5_beat_sheet")
        chapter_title = _resolve_chapter_title(beat, chapter_summary, prose, seq)
        published_at = datetime.now(timezone.utc).isoformat()
        fallbacks: dict[str, str] = result.get("fallbacks") or {}
        fallback_line = ""
        if fallbacks:
            logger.warning("Chapter %s committed with node fallbacks: %s", chapter_id, fallbacks)
            fallback_line = "fallbacks: " + ", ".join(sorted(fallbacks)) + "\n"
        md_content = f"""---
chapter_id: {chapter_id}
title: {chapter_title}
word_count: {word_count}
published_at: {published_at}
status: published
{fallback_line}---

{prose}
"""
        fd, tmp_md_name = tempfile.mkstemp(prefix=f"{md_path.name}.", suffix=".tmp", dir=chapters_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(md_content)
            os.replace(tmp_md_name, md_path)
        except Exception:
            try:
                os.unlink(tmp_md_name)
            except OSError:
                pass
            raise

        # Update manifest
        manifest.progress["current_chapter"] = seq
        manifest.progress["total_published_words"] = manifest.progress.get("total_published_words", 0) + word_count
        manifest.quality_gate["current_chapter_reject_count"] = 0
        self._write_manifest(project_dir, manifest)  # commit point
        return manifest

    def run_single_cycle(self) -> dict[str, Any]:
        """Execute one scheduling cycle — delegates to TimeSlottedScheduler.

        Called by cron every 5 min. Finds the active project, generates
        one chapter, and exits.
        """
        return self._scheduler.run_cycle(self.llm)

    def run_scheduled_projects(self) -> list[dict[str, Any]]:
        """Legacy entry point — runs one scheduling cycle.

        Kept for backward compatibility with existing scripts and tests.
        The new recommended entry point is run_single_cycle().
        """
        result = self._scheduler.run_cycle(self.llm)
        return [result] if result.get("project_id") else []

    def _apply_reader_decisions(self, project_id: str, chapter_seq: int, state: ChapterState) -> None:
        """将读者投票结果注入当前章节上下文（剧情抉择 + 角色人气）。"""
        if chapter_seq <= 1:
            return
        located = resolve_project_location(self.workspace, project_id)
        if located is None:
            raise ValueError(f"Project '{project_id}' not found")
        project_dir, canonical_id = located
        interact = InteractService(project_dir)
        reader_context: dict[str, Any] = {}

        # 1. 上一章剧情抉择胜出选项。投票截止于下一章开始生成：仍在进行的抉择此刻结算。
        for c in interact.store.list_plot_choices(canonical_id):
            if c.chapter_seq == chapter_seq - 1 and c.status == "active":
                self._close_choice(interact, c)
        choices = interact.store.list_plot_choices(canonical_id)
        for c in choices:
            if c.chapter_seq == chapter_seq - 1 and c.status == "resolved":
                if c.winner_option_id:
                    winner = next((o for o in c.options if o.option_id == c.winner_option_id), None)
                else:
                    effective, winner_id = self._resolve_plot_choice(c)
                    winner = next((o for o in c.options if o.option_id == winner_id), None) if effective else None
                    if not winner and c.options:
                        winner = c.options[0]  # fallback to option A

                if winner:
                    reader_context["previous_choice"] = {
                        "question": c.question,
                        "winner": winner.title,
                        "hint": winner.hint,
                    }
                break

        # 2. 当前角色人气排名
        try:
            polls = interact.store.list_character_polls(canonical_id)
            active_poll = next((p for p in polls if p.status == "active"), None)
            if active_poll and active_poll.candidates:
                ranked = sorted(active_poll.candidates, key=lambda c: c.vote_count, reverse=True)
                top3 = [{"name": c.name, "role": c.role, "votes": c.vote_count}
                        for c in ranked[:3] if c.vote_count > 0]
                if top3:
                    reader_context["character_popularity"] = {"top": top3}
        except Exception:
            logger.warning("loading character popularity failed for %s", project_id, exc_info=True)

        if not isinstance(state.n4_narrative_decision, dict):
            state.n4_narrative_decision = {}
        if reader_context:
            state.n4_narrative_decision["reader_context"] = reader_context

    def _resolve_plot_choice(self, choice: Any) -> tuple[bool, str | None]:
        """加权投票判定：仅阅读进度 ≥3 章的读者投票有效，权重=min(已读章数/10, 1.0)。
        阈值：加权总票数 ≥ 10 且胜出选项 > 50%。"""
        from ai_novel.db.connection import DBManager
        platform_db = self.workspace / "platform.db"
        weighted: dict[str, float] = {}
        canonical_id = choice.project_id
        try:
            located = resolve_project_location(self.workspace, choice.project_id)
            if located is None:
                raise ValueError(f"project {choice.project_id!r} not found")
            project_dir, canonical_id = located
            published = int(self._load_manifest(project_dir).progress.get("current_chapter", 0) or 0)
        except Exception:
            logger.warning(
                "failed to read published progress for %s; failing closed with published=0",
                choice.project_id,
                exc_info=True,
            )
            published = 0
            canonical_id = choice.project_id
        try:
            conn = DBManager.get(platform_db)
            query = """
                SELECT v.option_id, COALESCE(p.chapter_seq, 0) AS chapter_seq
                FROM plot_votes v
                LEFT JOIN reading_progress p
                  ON p.user_id = v.user_id AND p.project_id = ?
                WHERE v.choice_id = ?
                """
            rows = conn.execute(query, (canonical_id, choice.choice_id)).fetchall()
            for row in rows:
                try:
                    chapter_seq = int(row["chapter_seq"] or 0)
                except (TypeError, ValueError):
                    chapter_seq = 0
                chapter_seq = min(chapter_seq, published)
                if chapter_seq < 3:
                    continue
                weight = min(chapter_seq / 10.0, 1.0)
                weighted[row["option_id"]] = weighted.get(row["option_id"], 0.0) + weight
        except Exception:
            logger.exception("weighted vote tally failed for %s; falling back to default option", choice.choice_id)
            return False, None

        total = sum(weighted.values())
        if total < 10:
            return False, None  # 未达阈值
        winner = max(weighted, key=weighted.get)
        if weighted[winner] / total <= 0.5:
            return False, None  # 未过半
        return True, winner

    def _auto_create_interactions(self, project_id: str, chapter_seq: int, state: ChapterState) -> None:
        """根据新章节的 beat_sheet 创建剧情抉择。"""
        located = resolve_project_location(self.workspace, project_id)
        if located is None:
            raise ValueError(f"Project '{project_id}' not found")
        project_dir, canonical_id = located
        interact = InteractService(project_dir)
        beat = state.n5_beat_sheet
        if not beat or not beat.has_plot_choice:
            return
        if any(c.chapter_seq == chapter_seq for c in interact.list_plot_choices(canonical_id)):
            return  # already created (idempotent on retry)

        plot_data = getattr(beat, "plot_choice", {}) or {}
        question = plot_data.get("question") or beat.plot_choice_hint or "接下来会发生什么？"
        option_a = plot_data.get("option_a") or "选项A"
        impact_a = plot_data.get("impact_a") or "→ 进入A分支"
        option_b = plot_data.get("option_b") or "选项B"
        impact_b = plot_data.get("impact_b") or "→ 进入B分支"

        options = [
            PlotOption(option_id="opt_a", label="选择一", title=option_a, description="", hint=impact_a),
            PlotOption(option_id="opt_b", label="选择二", title=option_b, description="", hint=impact_b),
        ]
        chapter_title = _resolve_chapter_title(beat, None, "", chapter_seq)
        interact.create_plot_choice(
            project_id=canonical_id,
            chapter_seq=chapter_seq,
            chapter_title=chapter_title,
            question=question,
            description="",
            options=options,
            deadline=self._next_generation_time(canonical_id, project_dir=project_dir),
        )

    def _next_generation_time(self, project_id: str, project_dir: Path | None = None) -> datetime:
        """When the next chapter is expected: the plot-choice deadline shown to readers.

        Voting actually ends when that chapter starts generating (see
        _close_previous_choice), so a late or early run never strands a choice.
        """
        from ai_novel.orchestrator.scheduler import as_utc, compute_next_scheduled, wall_clock
        if project_dir is None:
            located = resolve_project_location(self.workspace, project_id)
            if located is None:
                raise ValueError(f"Project '{project_id}' not found")
            project_dir, _canonical_id = located
        else:
            project_dir = Path(project_dir)
            if project_dir.name != project_id:
                raise ValueError(
                    f"project_dir {project_dir.name!r} does not match project_id {project_id!r}"
                )
            project_dir = self._project_dir(project_id)
        manifest = self._load_manifest(project_dir)
        freq = manifest.schedule.get("frequency_hours", 24)
        window = manifest.schedule.get("preferred_time_window")
        now = datetime.now(timezone.utc)
        local = wall_clock(now, self._scheduler.config.timezone)
        try:
            return as_utc(compute_next_scheduled(local, freq, window))
        except (ValueError, TypeError):
            logger.warning(
                "invalid preferred_time_window %r for %s; treating as no window",
                window, project_id,
            )
            return as_utc(compute_next_scheduled(local, freq, None))

    def _close_choice(self, interact: InteractService, choice: Any) -> None:
        """Resolve a plot choice by the weighted rule; default to option A when it isn't decisive."""
        effective, winner_id = self._resolve_plot_choice(choice)
        option_ids = [o.option_id for o in choice.options]
        if not (effective and winner_id in option_ids):
            # 未达阈值 / 未过半 → 默认选项 A（无 opt_a 时取第一个选项）
            winner_id = "opt_a" if "opt_a" in option_ids else (option_ids[0] if option_ids else None)
        interact.close_plot_choice(choice.choice_id, winner_option_id=winner_id)

    def _daily_maintenance(self, project_id: str | None = None) -> None:
        """每日维护：截止过期抉择、生成周投票、发送通知。"""
        targets: list[tuple[Path, ProjectManifest]] = []
        if project_id is not None:
            project_dir = self._project_dir(project_id)
            targets.append((project_dir, self._load_manifest(project_dir)))
        elif self.workspace.exists():
            for project_dir in iter_safe_project_dirs(self.workspace):
                try:
                    manifest = self._load_manifest(project_dir)
                except Exception:
                    logger.warning(
                        "skipping maintenance for project with invalid manifest: %s",
                        project_dir.name,
                        exc_info=True,
                    )
                    continue
                targets.append((project_dir, manifest))
        for project_dir, manifest in targets:
            pid = project_dir.name
            try:
                interact: InteractService | None = None
                # 1. 截止过期抉择（含加权判定）；仅在已有 novel.db 时打开，避免给未确认项目建库
                if (project_dir / "novel.db").exists():
                    interact = InteractService(project_dir)
                    for choice in interact.store.list_plot_choices(pid):
                        if choice.status != "active" or choice.deadline is None:
                            continue
                        deadline = choice.deadline
                        if deadline.tzinfo is None:
                            deadline = deadline.replace(tzinfo=timezone.utc)
                        if deadline < datetime.now(timezone.utc):
                            self._close_choice(interact, choice)

                # 2. 仅为连载中项目创建本周角色投票（若本周尚未创建，无需卡死在周一）
                if manifest.status == "serializing":
                    from ai_novel.orchestrator.scheduler import wall_clock
                    today = wall_clock(datetime.now(timezone.utc), self._scheduler.config.timezone)
                    week_label = today.strftime("%Y-W%W")
                    if interact is None:
                        interact = InteractService(project_dir)
                    all_polls = interact.store.list_character_polls(pid)
                    existing = [p for p in all_polls if p.week_label == week_label]
                    if not existing:
                        self._create_character_poll(project_dir, pid, week_label, interact)
            except Exception:
                if project_id is not None:
                    raise
                logger.warning(
                    "daily maintenance failed for project %s", pid, exc_info=True
                )

    def _create_character_poll(self, project_dir: Path, project_id: str, week_label: str, interact: InteractService) -> CharacterPoll | None:
        """从 Psycho_Matrix (L2) 读取角色，创建本周角色人气投票。"""
        try:
            payload = L2Store(project_dir).read_payload("Psycho_Matrix")
            candidates: list[CharacterCandidate] = []

            protagonist = payload.get("protagonist")
            if isinstance(protagonist, dict):
                name = protagonist.get("name")
                if isinstance(name, str) and name.strip():
                    role = protagonist.get("role", "主角")
                    if not isinstance(role, str):
                        role = "主角"
                    candidates.append(CharacterCandidate(
                        candidate_id=f"c_{project_id}_p",
                        name=name,
                        role=role,
                        quote="",
                        avatar_gradient=["#4a4540", "#2c2a26"],
                    ))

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
                    candidates.append(CharacterCandidate(
                        candidate_id=f"c_{project_id}_{i}",
                        name=name,
                        role=role,
                        quote="",
                        avatar_gradient=["#6b7b6b", "#4a554a"],
                    ))

            if candidates:
                return interact.create_character_poll(
                    project_id=project_id,
                    week_label=week_label,
                    question="本周你最关心的角色是？",
                    candidates=candidates,
                )
            return None
        except Exception:
            logger.warning("Failed to create character poll for %s", project_id, exc_info=True)
            return None
