"""Scalar extraction shared by online decisions, collectives and flight logs."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import Any


def metric_float(value: Any) -> float | None:
    """Preserve non-finite values and unwrap real, zero-dimensional framework metrics."""
    if type(value) is float:
        return value
    if isinstance(value, (int, float)):
        return None if isinstance(value, bool) else float(value)
    # A single-element *vector* can also implement item(). Check rank first.
    if getattr(value, "ndim", None) != 0:
        return None
    item = getattr(value, "item", None)
    if not callable(item):
        return None
    try:
        scalar = item()
    except (TypeError, ValueError, RuntimeError, OverflowError):
        # An unreadable scalar must still reach the non-finite check on every rank.
        return float("nan")
    if isinstance(scalar, bool) or not isinstance(scalar, Real):
        return None
    return float(scalar)


def scalar_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    return {str(k): val for k, raw in metrics.items() if (val := metric_float(raw)) is not None}
