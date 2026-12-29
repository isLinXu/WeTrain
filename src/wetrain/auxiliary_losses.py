"""Compatibility re-export shim for wetrain.torch.auxiliary_losses."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.auxiliary_losses import (
    AuxiliaryLossAggregator,
    AuxiliaryLossProvider,
    collect_auxiliary_losses,
    has_auxiliary_losses,
)

__all__ = [
    "AuxiliaryLossAggregator",
    "AuxiliaryLossProvider",
    "collect_auxiliary_losses",
    "has_auxiliary_losses",
]

_warn_flat_shim_import("wetrain.auxiliary_losses", "wetrain.torch.auxiliary_losses")
del _warn_flat_shim_import
