"""Compatibility re-export shim for wetrain.orchestration.agent_checkpoint."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.agent_checkpoint import (
    _agent_tree,
    collect_agent_checkpoint_state,
    prepare_agent_checkpoint_restore,
    restore_agent_checkpoint_state,
)

__all__ = [
    "_agent_tree",
    "collect_agent_checkpoint_state",
    "prepare_agent_checkpoint_restore",
    "restore_agent_checkpoint_state",
]

_warn_flat_shim_import("wetrain.agent_checkpoint", "wetrain.orchestration.agent_checkpoint")
del _warn_flat_shim_import
