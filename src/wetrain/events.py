"""Compatibility re-export shim for wetrain.core.events."""

from __future__ import annotations

from .core.events import (
    Event,
    EventLog,
    EventLogConfig,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Event",
    "EventLog",
    "EventLogConfig",
]

_warn_flat_shim_import("wetrain.events", "wetrain.core.events")
del _warn_flat_shim_import
