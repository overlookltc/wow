"""Single source of truth for chapter quality-gate score evaluation."""

from typing import Any

N9_LOW_SCORE_LIMIT = 3


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scores_mapping(report: Any) -> dict[str, Any] | None:
    if not isinstance(report, dict):
        return None
    scores = report.get("scores")
    if scores is None:
        return {}
    return scores if isinstance(scores, dict) else None


def has_invalid_scores(report: Any) -> bool:
    return _scores_mapping(report) is None


def review_unavailable(report: Any) -> bool:
    return isinstance(report, dict) and bool(report.get("review_unavailable"))


def wants_revision(report: Any, verdict_key: str) -> bool:
    return (
        isinstance(report, dict)
        and report.get(verdict_key) == "Revise"
        and not review_unavailable(report)
    )


def scores_below_thresholds(
    report: dict[str, Any], thresholds: dict[str, Any] | None
) -> list[str]:
    scores = _scores_mapping(report)
    if scores is None:
        return ["scores 非对象"]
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
        return ["scores 非对象"]
    return [
        f"{key}={value}"
        for key, value in scores.items()
        if _is_number(value) and value < 6
    ]


def low_score_count(report: dict[str, Any]) -> int:
    scores = _scores_mapping(report)
    if not isinstance(scores, dict):
        return 0
    return sum(
        1 for value in scores.values()
        if _is_number(value) and value < 6
    )
