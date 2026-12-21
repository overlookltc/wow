import json
import logging
from pathlib import Path
from typing import Any

from ai_novel.memory.l2_store import coerce_ams_business, read_ams_envelope
from ai_novel.models import AMSDocument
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
        self._ams_envelope: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        default = {"volume_curves": [], "current_curve": {"volume": 1, "chapter_in_volume": 0, "recent_tension": [], "rolling_average": 0, "next_chapter_target": 3, "on_track": True, "breathing_time": False, "alerts": []}}
        if not self._path.exists():
            self._ams_envelope = None
            return default
        data = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Tension file is not a JSON object: {self._path}")
        envelope, business = coerce_ams_business(data, default)
        if not isinstance(business.get("current_curve"), dict):
            raise ValueError(f"Tension current_curve is not an object: {self._path}")
        if not isinstance(business.get("volume_curves"), list):
            raise ValueError(f"Tension volume_curves is not a list: {self._path}")
        self._ams_envelope = envelope
        return business

    def save(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        envelope = self._ams_envelope if self._ams_envelope is not None else read_ams_envelope(self._path)
        base = AMSDocument(
            agent_id="tension-tracker",
            module_name="Tension_Architecture",
            module_type="L2_GLOBAL_STATE",
            updated_by="tension-tracker",
            payload=data,
        ).model_dump(mode="json")
        if envelope is not None:
            base.update(envelope)
        base["payload"] = data
        self._ams_envelope = base
        atomic_write_json(self._path, base, ensure_ascii=False)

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
