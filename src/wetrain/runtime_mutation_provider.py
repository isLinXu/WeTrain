"""Compatibility re-export shim for wetrain.governance.runtime_mutation_provider."""

from __future__ import annotations

from .governance.runtime_mutation_provider import (
    AgentMutationView,
    RuntimeMutationProvider,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "AgentMutationView",
    "RuntimeMutationProvider",
]

_warn_flat_shim_import("wetrain.runtime_mutation_provider", "wetrain.governance.runtime_mutation_provider")
del _warn_flat_shim_import
