"""Shared validation for controls that affect native training semantics."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

_NON_NEGATIVE_CONTROL_ACTIONS = frozenset(
    {
        "adjust_max_grad_norm",
        "adjust_kl_coefficient",
        "adjust_entropy_coefficient",
        "adjust_scheduler_gamma",
        "set_data_curriculum",
        "set_hard_sample_weight",
    }
)


def normalize_native_control_value(action: str, value: Any) -> float:
    """Return a finite scalar and enforce action-specific non-negative domains."""
    if isinstance(value, bool):
        raise ValueError(f"{action} must be a finite numeric scalar")
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{action} must be a finite numeric scalar") from exc
    if not isfinite(normalized):
        raise ValueError(f"{action} must be a finite numeric scalar")
    if action in _NON_NEGATIVE_CONTROL_ACTIONS and normalized < 0:
        raise ValueError(f"{action} must be non-negative")
    return normalized


def normalize_data_weights(weights: Any) -> dict[str, float]:
    """Validate and normalize named source weights to a probability mapping."""
    if not isinstance(weights, Mapping):
        raise ValueError("data weights must be a mapping")

    normalized: dict[str, float] = {}
    for key, value in weights.items():
        if isinstance(value, bool):
            raise ValueError("data weights must be finite numbers")
        try:
            numeric_value = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("data weights must be finite numbers") from exc
        if not isfinite(numeric_value):
            raise ValueError("data weights must be finite numbers")
        name = str(key)
        if name in normalized:
            raise ValueError(f"data weight keys are duplicated after string conversion: {name!r}")
        normalized[name] = max(0.0, numeric_value)

    scale = max(normalized.values(), default=0.0)
    if normalized and scale <= 0:
        raise ValueError("data weights must contain at least one positive value")
    if scale > 0:
        scaled = {name: value / scale for name, value in normalized.items()}
        total = sum(scaled.values())
        normalized = {name: value / total for name, value in scaled.items()}
    return normalized
