"""Compatibility re-export shim for wetrain.orchestration.agent_safety."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.agent_safety import (
    EarlyStoppingAgent,
    GradientExplosionGuard,
    GradientHealthAgent,
    LossSpikeRollbackAgent,
    PlateauLRDecayAgent,
    WarmupLRAgent,
)

__all__ = [
    "EarlyStoppingAgent",
    "GradientExplosionGuard",
    "GradientHealthAgent",
    "LossSpikeRollbackAgent",
    "PlateauLRDecayAgent",
    "WarmupLRAgent",
]

_warn_flat_shim_import("wetrain.agent_safety", "wetrain.orchestration.agent_safety")
del _warn_flat_shim_import
