"""Compatibility re-export shim for wetrain.ops.learning_rate."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.learning_rate import (
    capture_group_learning_rates,
    normalize_learning_rate,
    restore_group_learning_rates,
    set_group_learning_rate_values,
    set_group_learning_rates,
)

__all__ = [
    "capture_group_learning_rates",
    "normalize_learning_rate",
    "restore_group_learning_rates",
    "set_group_learning_rate_values",
    "set_group_learning_rates",
]

_warn_flat_shim_import("wetrain.learning_rate", "wetrain.ops.learning_rate")
del _warn_flat_shim_import
