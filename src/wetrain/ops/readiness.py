"""Production-readiness analysis — re-export shim over focused sub-modules.

- ``readiness_scoring``: issue/report model, action classifications, scoring.
- ``readiness_checks``: :class:`ProductionReadinessChecker` check logic.

This module preserves the historical ``wetrain.readiness`` import surface.
"""

from __future__ import annotations

from .readiness_checks import ProductionReadinessChecker
from .readiness_scoring import (
    HIGH_RISK_ACTIONS,
    LLM_AGENT_NAMES,
    MUTATING_ACTIONS,
    SHARDED_BACKEND_MUTATION_ACTIONS,
    ProductionReadinessIssue,
    ProductionReadinessReport,
)

__all__ = [
    "HIGH_RISK_ACTIONS",
    "LLM_AGENT_NAMES",
    "MUTATING_ACTIONS",
    "SHARDED_BACKEND_MUTATION_ACTIONS",
    "ProductionReadinessChecker",
    "ProductionReadinessIssue",
    "ProductionReadinessReport",
]
