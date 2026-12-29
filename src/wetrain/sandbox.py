"""Compatibility re-export shim for wetrain.governance.sandbox."""

from __future__ import annotations

from .governance.sandbox import (
    AgentSandbox,
    SandboxAction,
    SandboxCloneError,
    SandboxResult,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "AgentSandbox",
    "SandboxAction",
    "SandboxCloneError",
    "SandboxResult",
]

_warn_flat_shim_import("wetrain.sandbox", "wetrain.governance.sandbox")
del _warn_flat_shim_import
