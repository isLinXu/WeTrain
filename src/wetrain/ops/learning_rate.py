"""Learning-rate writeback shared by managed and foreign optimizers."""
from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from math import isfinite
from numbers import Number
from typing import Any, SupportsFloat, cast


def normalize_learning_rate(value: Any) -> float:
    """Read a finite non-negative Python or scalar-tensor learning rate."""
    if isinstance(value, bool):
        raise ValueError("Native learning rate must be finite and non-negative")
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Native learning rate must be a finite scalar") from exc
    else:
        scalar = value
    if isinstance(scalar, bool) or not isinstance(scalar, Number):
        raise ValueError("Native learning rate must be finite and non-negative")
    try:
        normalized = float(cast(SupportsFloat, scalar))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Native learning rate must be finite and non-negative") from exc
    if not isfinite(normalized) or normalized < 0:
        raise ValueError("Native learning rate must be finite and non-negative")
    return normalized


def _fill_lr_tensor(value: Any, scalar: float) -> bool:
    """Update a mutable scalar tensor in place so captured graphs keep its address."""
    fill = getattr(value, "fill_", None)
    if not callable(fill) or not callable(getattr(value, "item", None)):
        return False
    if getattr(value, "requires_grad", False):
        # Import torch only for the uncommon trainable tensor-LR case; it remains
        # an optional dependency for scalar-only and non-PyTorch foreign trainers.
        import torch

        with torch.no_grad():
            fill(scalar)
    else:
        fill(scalar)
    return True


def _is_mutable_scalar_tensor(value: Any) -> bool:
    return callable(getattr(value, "fill_", None)) and callable(getattr(value, "item", None))


def capture_group_learning_rates(
    groups: Sequence[MutableMapping[str, Any]],
) -> list[tuple[MutableMapping[str, Any], Any, float]]:
    """Capture LR references and values so in-place tensor changes can be rolled back."""
    snapshot = []
    for group in groups:
        original = group["lr"]
        snapshot.append((group, original, normalize_learning_rate(original)))
    return snapshot


def restore_group_learning_rates(
    snapshot: Sequence[tuple[MutableMapping[str, Any], Any, float]],
) -> None:
    """Restore both LR values and original scalar-tensor references."""
    errors: list[Exception] = []
    for group, original, value in snapshot:
        try:
            if _is_mutable_scalar_tensor(original):
                _fill_lr_tensor(original, value)
            if group.get("lr") is not original:
                group["lr"] = original
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    if errors:
        raise RuntimeError("learning-rate rollback could not restore every group") from errors[0]


def set_group_learning_rate_values(
    groups: Sequence[MutableMapping[str, Any]], values: Sequence[float],
) -> None:
    """Set per-group LRs transactionally while preserving scalar tensor identity."""
    if len(groups) != len(values):
        raise ValueError("one learning-rate value is required for each optimizer group")
    targets = [normalize_learning_rate(value) for value in values]
    snapshot = capture_group_learning_rates(groups)

    aliased_tensor_values: dict[int, float] = {}
    for (_group, original, _previous), value in zip(snapshot, targets, strict=True):
        if _is_mutable_scalar_tensor(original):
            previous_target = aliased_tensor_values.setdefault(id(original), value)
            if previous_target != value:
                raise ValueError("one LR tensor cannot represent different values in multiple groups")

    try:
        for (group, original, _previous), value in zip(snapshot, targets, strict=True):
            if not _fill_lr_tensor(original, value):
                group["lr"] = value
            elif group["lr"] is not original:
                group["lr"] = original
    except Exception as write_error:
        try:
            restore_group_learning_rates(snapshot)
        except Exception as rollback_error:  # noqa: BLE001
            raise RuntimeError(
                "learning-rate write failed and rollback could not restore every group: "
                f"{rollback_error}"
            ) from write_error
        raise


def set_group_learning_rates(groups: Sequence[MutableMapping[str, Any]], target: float) -> None:
    """Set the first group's LR, preserving differential group ratios and LR tensor identity.

    A zero reference with nonzero sibling groups has no defined scale. Reject
    it before writing instead of silently flattening heterogeneous groups.
    Scalar-tensor LRs are updated in place so CUDA Graph captures retain their
    referenced device allocation. Writes are compensated if a group rejects assignment.
    """
    target_value = normalize_learning_rate(target)
    if not groups:
        return
    snapshot = capture_group_learning_rates(groups)
    previous = [value for _group, _original, value in snapshot]
    if previous[0] == 0 and any(previous):
        raise ValueError("cannot scale heterogeneous groups from a zero reference learning rate")
    values = (
        [target_value * (value / previous[0]) for value in previous]
        if previous[0]
        else [target_value] * len(groups)
    )
    if any(not isfinite(value) for value in values):
        raise ValueError("scaled learning rates must be finite")

    set_group_learning_rate_values(groups, values)
