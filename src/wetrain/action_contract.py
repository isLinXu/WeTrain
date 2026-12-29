"""Compatibility re-export shim for wetrain.governance.action_contract."""

from __future__ import annotations

from .governance.action_contract import (
    ACTION_ALIASES,
    ACTION_CONTRACTS,
    AGENT_FORWARDED_METHODS,
    FOREIGN_CONTROL_STATE_FIELDS,
    FOREIGN_TRAINER_ARGS,
    FOREIGN_WRITEBACK_ACTIONS,
    INTERVENTION_ACTION_DEPENDENCIES,
    INTERVENTION_REQUIRED_ACTIONS,
    RECOVERY_EXEMPT_ACTIONS,
    ActionContract,
    canonical_action,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "ActionContract",
    "ACTION_CONTRACTS",
    "ACTION_ALIASES",
    "INTERVENTION_REQUIRED_ACTIONS",
    "INTERVENTION_ACTION_DEPENDENCIES",
    "RECOVERY_EXEMPT_ACTIONS",
    "AGENT_FORWARDED_METHODS",
    "FOREIGN_CONTROL_STATE_FIELDS",
    "FOREIGN_TRAINER_ARGS",
    "FOREIGN_WRITEBACK_ACTIONS",
    "canonical_action",
]

_warn_flat_shim_import("wetrain.action_contract", "wetrain.governance.action_contract")
del _warn_flat_shim_import
