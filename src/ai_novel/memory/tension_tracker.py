import json
import logging
from pathlib import Path
from typing import Any

from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)

_BREATHING_MAX_TENSION = 3
_CONSECUTIVE_PEAK_LIMIT = 3
_DEVIATION_WARN_THRESHOLD = 2.0


class TensionTracker:
    """Per-volume tension curve management with breathing time enforcement."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self._path = self.root / "l2_nusg" / "Tension_Architecture.json"

    def load(self) -> dict[str, Any]:
        default = {"volume_curves": [], "current_curve": {"volume": 1, "chapter_in_volume": 0, "recent_tension": [], "rolling_average": 0, "next_chapter_target": 3, "on_track": True, "breathing_time": False, "alerts": []}}
        if not self._path.exists():
            return default
        data = json.loads(self._path.read_text(encoding="utf-8"))
        for key in default:
            data.setdefault(key, default[key])
        return data

    def save(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self._path, data, ensure_ascii=False)

    def update(self, chapter_tension_avg: float, chapter_in_volume: int, volume: int | None = None) -> dict[str, Any]:
        data = self.load()
        curve = data["current_curve"]
        if volume is not None:
            curve["volume"] = volume
        curve["chapter_in_volume"] = chapter_in_volume
        recent = list(curve.get("recent_tension", []))[-10:]
        recent.append(chapter_tension_avg)
        curve["recent_tension"] = recent[-10:]
        curve["rolling_average"] = sum(recent[-5:]) / min(5, len(recent)) if recent else 0

        curve["next_chapter_target"] = self._predict_next_target(curve, data.get("volume_curves", []))
        curve["alerts"] = []

        return self._evaluate(curve, chapter_tension_avg, data)

    def _evaluate(self, curve: dict[str, Any], avg: float, data: dict[str, Any]) -> dict[str, Any]:
        verdict = "PASS"
        reason = ""

        if curve.get("breathing_time") and avg > _BREATHING_MAX_TENSION:
            verdict = "REJECT"
            reason = f"Breathing chapter required but tension={avg:.1f} > {_BREATHING_MAX_TENSION}"
            curve["alerts"].append(reason)
            curve["on_track"] = False
            data["current_curve"] = curve
            self.save(data)
            return {"verdict": verdict, "reason": reason, "curve": curve}

        if curve.get("breathing_time") and avg <= _BREATHING_MAX_TENSION:
            curve["breathing_time"] = False

        recent = curve.get("recent_tension", [])
        if len(recent) >= _CONSECUTIVE_PEAK_LIMIT and all(t >= 9 for t in recent[-_CONSECUTIVE_PEAK_LIMIT:]):
            curve["breathing_time"] = True
            verdict = "FORCE_BREATHE"
            reason = f"High tension for {_CONSECUTIVE_PEAK_LIMIT} consecutive chapters — next chapter must be rest"
            curve["alerts"].append(reason)

        target = curve.get("next_chapter_target", 5)
        if abs(avg - target) >= _DEVIATION_WARN_THRESHOLD:
            if verdict == "PASS":
                verdict = "WARN"
            reason += f" | Tension deviation: {avg:.1f} vs target {target:.1f}"

        curve["on_track"] = verdict != "REJECT"
        data["current_curve"] = curve
        self.save(data)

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
