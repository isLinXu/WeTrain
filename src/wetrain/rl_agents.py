"""Compatibility re-export shim for wetrain.orchestration.rl_agents."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.rl_agents import (
    EntropyCollapseAgent,
    KLDivergenceGuard,
    RewardCollapseRollbackAgent,
)

__all__ = [
    "EntropyCollapseAgent",
    "KLDivergenceGuard",
    "RewardCollapseRollbackAgent",
]

_warn_flat_shim_import("wetrain.rl_agents", "wetrain.orchestration.rl_agents")
del _warn_flat_shim_import
