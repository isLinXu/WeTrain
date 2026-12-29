"""Compatibility re-export shim for wetrain.torch.loss_strategy."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.loss_strategy import (
    CallableLossStrategy,
    DefaultLossStrategy,
    LossStrategy,
    ReducingLossStrategy,
)

__all__ = [
    "CallableLossStrategy",
    "DefaultLossStrategy",
    "LossStrategy",
    "ReducingLossStrategy",
]

_warn_flat_shim_import("wetrain.loss_strategy", "wetrain.torch.loss_strategy")
del _warn_flat_shim_import
