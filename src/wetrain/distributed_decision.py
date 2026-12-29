"""Compatibility re-export shim for wetrain.torch.distributed_decision."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.distributed_decision import (
    BroadcastDecision,
    DecisionTransport,
    LocalDecisionTransport,
)

__all__ = [
    "BroadcastDecision",
    "DecisionTransport",
    "LocalDecisionTransport",
]

_warn_flat_shim_import("wetrain.distributed_decision", "wetrain.torch.distributed_decision")
del _warn_flat_shim_import
