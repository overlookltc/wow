"""PostgreSQL-backed tension tracker storing state in ``l2_documents`` via ``L2Store``."""
from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from typing import Any

import psycopg

from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

_MODULE_NAME = "Tension_Architecture"
_BREATHING_MAX_TENSION = 3
_CONSECUTIVE_PEAK_LIMIT = 3
_DEVIATION_WARN_THRESHOLD = 2.0

_DEFAULT_PAYLOAD: dict[str, Any] = {
    "volume_curves": [],
    "current_curve": {
        "volume": 1,
        "chapter_in_volume": 0,
        "recent_tension": [],
        "recent_peaks": [],
        "rolling_average": 0,
        "next_chapter_target": 3,
        "on_track": True,
        "breathing_time": False,
        "alerts": [],
    },
}


class TensionTracker:
    """Per-volume tension curve management with breathing time enforcement."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._l2 = L2Store(self.project_id)

    def load(self, conn: psycopg.Connection[Any] | None = None) -> dict[str, Any]:
        doc = self._l2.read(_MODULE_NAME, conn=conn)
        default = copy.deepcopy(_DEFAULT_PAYLOAD)
        if doc is None:
            return default
        business = dict(doc.payload)
        for key, value in default.items():
            if key not in business:
                business[key] = value
        if not isinstance(business.get("current_curve"), dict):
            raise ValueError(
                f"Tension current_curve is not an object for project '{self.project_id}'"
            )
        if not isinstance(business.get("volume_curves"), list):
            raise ValueError(
                f"Tension volume_curves is not a list for project '{self.project_id}'"
            )
        return business

    def save(
        self,
        data: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(data, dict):
            raise ValueError(f"Tension payload must be a dict, got {type(data).__name__}")
        if not isinstance(data.get("current_curve"), dict):
            raise ValueError(
                f"Tension current_curve is not an object for project '{self.project_id}'"
            )
        if not isinstance(data.get("volume_curves"), list):
            raise ValueError(
                f"Tension volume_curves is not a list for project '{self.project_id}'"
            )
        # Fail closed if the existing row is corrupt instead of overwriting it silently.
        self._l2.read(_MODULE_NAME, conn=conn)
        doc = AMSDocument(
            agent_id="tension-tracker",
            module_name=_MODULE_NAME,
            module_type="L2_GLOBAL_STATE",
            update_timestamp=datetime.now(timezone.utc),
            updated_by="tension-tracker",
            payload=data,
        )
        self._l2.write(doc, conn=conn)

    def update(
        self,
        chapter_tension_avg: float,
        chapter_in_volume: int,
        volume: int | None = None,
        conn: psycopg.Connection[Any] | None = None,
        *,
        chapter_peak: float | None = None,
    ) -> dict[str, Any]:
        """Record a chapter. ``chapter_peak`` is its highest tension (default: the average).

        Peaks decide when a rest chapter is due: an average of 9 is out of reach for a
        chapter that opens and closes calmly.
        """
        data = self.load(conn=conn)
        curve = data["current_curve"]
        if volume is not None:
            curve["volume"] = volume
        curve["chapter_in_volume"] = chapter_in_volume
        recent = list(curve.get("recent_tension", []))[-10:]
        recent.append(chapter_tension_avg)
        curve["recent_tension"] = recent[-10:]
        peaks = list(curve.get("recent_peaks", []))
        peaks.append(chapter_tension_avg if chapter_peak is None else chapter_peak)
        curve["recent_peaks"] = peaks[-10:]
        curve["rolling_average"] = sum(recent[-5:]) / min(5, len(recent)) if recent else 0

        curve["next_chapter_target"] = self._predict_next_target(curve, data.get("volume_curves", []))
        curve["alerts"] = []

        return self._evaluate(curve, chapter_tension_avg, data, conn=conn)

    def _evaluate(
        self,
        curve: dict[str, Any],
        avg: float,
        data: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        verdict = "PASS"
        reason = ""

        if curve.get("breathing_time") and avg > _BREATHING_MAX_TENSION:
            verdict = "REJECT"
            reason = f"Breathing chapter required but tension={avg:.1f} > {_BREATHING_MAX_TENSION}"
            curve["alerts"].append(reason)
            curve["on_track"] = False
            data["current_curve"] = curve
            self.save(data, conn=conn)
            return {"verdict": verdict, "reason": reason, "curve": curve}

        if curve.get("breathing_time") and avg <= _BREATHING_MAX_TENSION:
            curve["breathing_time"] = False

        peaks = curve.get("recent_peaks", [])
        if len(peaks) >= _CONSECUTIVE_PEAK_LIMIT and all(
            t >= 9 for t in peaks[-_CONSECUTIVE_PEAK_LIMIT:]
        ):
            curve["breathing_time"] = True
            verdict = "FORCE_BREATHE"
            reason = (
                f"High tension for {_CONSECUTIVE_PEAK_LIMIT} consecutive chapters "
                "— next chapter must be rest"
            )
            curve["alerts"].append(reason)

        target = curve.get("next_chapter_target", 5)
        if abs(avg - target) >= _DEVIATION_WARN_THRESHOLD:
            if verdict == "PASS":
                verdict = "WARN"
            reason += f" | Tension deviation: {avg:.1f} vs target {target:.1f}"

        curve["on_track"] = verdict != "REJECT"
        data["current_curve"] = curve
        self.save(data, conn=conn)

        return {"verdict": verdict, "reason": reason, "curve": curve}

    @staticmethod
    def _predict_next_target(curve: dict[str, Any], volume_curves: list[dict[str, Any]]) -> float:
        vol = curve.get("volume", 1)
        for vc in volume_curves:
            if vc.get("volume") == vol:
                start = vc.get("target_start_tension", 3)
                end = vc.get("target_end_tension", 7)
                total = vc.get("chapter_count", 30)
                if not total or total <= 0:
                    total = 30
                current = curve.get("chapter_in_volume", 1)
                progress = min(current / total, 1.0)
                return start + (end - start) * progress
        return curve.get("next_chapter_target", 5)
