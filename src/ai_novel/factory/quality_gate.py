"""Single source of truth for chapter quality-gate score evaluation."""

import math
from typing import Any

N9_LOW_SCORE_LIMIT = 3
_ALERTS = (
    ("ooc_alert", "Out of character"),
    ("world_violation_alert", "World rule broken"),
)
# The alert itself may spell out the secret, and these notes reach the agents who must not know it.
EARLY_REVEAL = "Reveal used too early: this chapter gives away something a later chapter reveals"
_NO_ALERT = {"", "none", "null", "n/a", "no", "false", "empty"}


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _scores_mapping(report: Any) -> dict[str, Any] | None:
    if not isinstance(report, dict):
        return None
    if "scores" not in report:
        return {}
    scores = report["scores"]
    return scores if isinstance(scores, dict) else None


def has_invalid_scores(report: Any) -> bool:
    scores = _scores_mapping(report)
    if scores is None:
        return True
    return any(not _is_number(value) for value in scores.values())


def review_unavailable(report: Any) -> bool:
    return isinstance(report, dict) and bool(report.get("review_unavailable"))


def wants_revision(report: Any, verdict_key: str) -> bool:
    return (
        isinstance(report, dict)
        and report.get(verdict_key) == "Revise"
        and not review_unavailable(report)
    )


def revision_scope(report: Any) -> str:
    """"prose" when the reviewer says edits to the text are enough; anything else means "plan"."""
    scope = report.get("revision_scope") if isinstance(report, dict) else None
    return "prose" if isinstance(scope, str) and scope.strip().lower() == "prose" else "plan"


def review_alerts(report: Any) -> list[str]:
    """The Beta Reader's open alerts as notes; "none" and similar words mean there is no alert."""
    if not isinstance(report, dict):
        return []

    def is_open(key: str) -> bool:
        return bool(report.get(key)) and str(report[key]).strip().rstrip(".").lower() not in _NO_ALERT

    alerts = [f"{label}: {report[key]}" for key, label in _ALERTS if is_open(key)]
    return alerts + ([EARLY_REVEAL] if is_open("early_reveal_alert") else [])


def scores_below_thresholds(
    report: dict[str, Any], thresholds: dict[str, Any] | None
) -> list[str]:
    scores = _scores_mapping(report)
    if scores is None:
        return ["scores is not an object"]
    if not isinstance(thresholds, dict):
        return []
    misses: list[str] = []
    for threshold_key, minimum in thresholds.items():
        if not isinstance(threshold_key, str) or not threshold_key.endswith("_min"):
            continue
        if not _is_number(minimum):
            continue
        dimension = threshold_key[: -len("_min")]
        value = scores.get(dimension)
        if dimension not in scores:
            misses.append(f"{dimension}=missing")
        elif not _is_number(value) or value < minimum:
            misses.append(f"{dimension}={value}")
    return misses


def low_scores(report: dict[str, Any]) -> list[str]:
    scores = _scores_mapping(report)
    if scores is None:
        return ["scores is not an object"]
    bad: list[str] = []
    for key, value in scores.items():
        if not _is_number(value):
            bad.append(f"{key}={value} (invalid score)")
        elif value < 6:
            bad.append(f"{key}={value}")
    return bad


def low_score_count(report: dict[str, Any]) -> int:
    scores = _scores_mapping(report)
    if not isinstance(scores, dict):
        return 0
    return sum(
        1 for value in scores.values()
        if not _is_number(value) or value < 6
    )
