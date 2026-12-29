"""Validation helpers for training and checkpoint step identifiers."""

from __future__ import annotations

from operator import index
from typing import SupportsIndex, cast


def validate_step_index(value: object, *, name: str = "step") -> int:
    """Return a non-negative integer step, rejecting booleans and coercion."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        normalized = index(cast(SupportsIndex, value))
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if normalized < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(normalized)


def step_sync_marker(value: object) -> int | None:
    """Return only safe step metadata for a distributed preflight signature."""
    try:
        return validate_step_index(value)
    except Exception:  # noqa: BLE001 - invalid values must fail inside the collective preflight.
        # Invalid local values are reported inside the collective preflight.
        # Never put arbitrary user objects in the distributed signature.
        return None
