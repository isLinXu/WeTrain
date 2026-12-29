from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from ..core.runtime_types import RuntimeResult
from .types import ResearchRunResult

_COMPLETED_STATUSES = frozenset({"completed", "goal_reached", "max_steps_reached", "stopped"})


def primary_metric_value(payload: Mapping[str, Any], primary_metric: str) -> Any:
    """Resolve one declared metric without substituting a different signal.

    Presence wins over validity: an explicit null/invalid value must not be
    hidden by a lower-precedence source.
    """
    if "metric" in payload:
        return payload["metric"]
    if primary_metric in payload:
        return payload[primary_metric]
    nested = payload.get("metrics")
    return nested.get(primary_metric) if isinstance(nested, Mapping) else None


def selection_rejection(run: ResearchRunResult, selection_metric: str) -> str | None:
    if run.status not in _COMPLETED_STATUSES:
        return f"status {run.status!r} is not a completed trial"
    if selection_value(run, selection_metric) is None:
        return f"{selection_metric!r} is missing, nonnumeric or nonfinite"
    return None


def best_run(
    runs: list[ResearchRunResult],
    direction: str,
    *,
    selection_metric: str = "metric",
) -> ResearchRunResult | None:
    candidates = [
        run
        for run in runs
        if selection_rejection(run, selection_metric) is None
    ]
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda item: selection_value(item, selection_metric) or 0.0,
        reverse=direction == "max",
    )[0]


def selection_value(run: ResearchRunResult, selection_metric: str) -> float | None:
    if selection_metric == "metric":
        return safe_float(run.metric)
    if selection_metric == "best_metric":
        return safe_float(run.best_metric)
    if selection_metric.startswith("metadata."):
        return safe_float(_nested_metadata(run.metadata, selection_metric.removeprefix("metadata.")))
    if selection_metric.startswith("metadata:"):
        return safe_float(_nested_metadata(run.metadata, selection_metric.removeprefix("metadata:")))
    return safe_float(run.metadata.get(selection_metric))


def variant_key(variant: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, _variant_value_key(value)) for key, value in variant.items()))


def safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def artifact_manifest_path(result: RuntimeResult) -> str | None:
    artifact = result.graph.snapshot().get("artifact_manifest", {})
    config = artifact.get("config", {}) if isinstance(artifact, dict) else {}
    path = config.get("path")
    return path if isinstance(path, str) and path else None


def _nested_metadata(metadata: Mapping[str, Any], path: str) -> Any:
    value: Any = metadata
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _variant_value_key(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True)
    except TypeError:
        return repr(value)
