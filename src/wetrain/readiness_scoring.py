"""Compatibility re-export shim for wetrain.ops.readiness_scoring."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.readiness_scoring import (
    HIGH_RISK_ACTIONS,
    LLM_AGENT_NAMES,
    MUTATING_ACTIONS,
    SHARDED_BACKEND_MUTATION_ACTIONS,
    ProductionReadinessIssue,
    ProductionReadinessReport,
    ReadinessScoringMixin,
)

__all__ = [
    "HIGH_RISK_ACTIONS",
    "LLM_AGENT_NAMES",
    "MUTATING_ACTIONS",
    "ProductionReadinessIssue",
    "ProductionReadinessReport",
    "ReadinessScoringMixin",
    "SHARDED_BACKEND_MUTATION_ACTIONS",
]

_warn_flat_shim_import("wetrain.readiness_scoring", "wetrain.ops.readiness_scoring")
del _warn_flat_shim_import
