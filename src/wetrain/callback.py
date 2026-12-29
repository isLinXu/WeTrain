"""Compatibility re-export shim for wetrain.core.callback."""

from __future__ import annotations

from .core.callback import (
    Callback,
    CallbackContext,
    CallbackHook,
    CallbackList,
    MetricLogger,
    ProfilingCallback,
    ProgressLogger,
    TimerCallback,
    TrackingCallback,
    logger,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Callback",
    "CallbackContext",
    "CallbackHook",
    "CallbackList",
    "MetricLogger",
    "ProfilingCallback",
    "ProgressLogger",
    "TimerCallback",
    "TrackingCallback",
    "logger",
]

_warn_flat_shim_import("wetrain.callback", "wetrain.core.callback")
del _warn_flat_shim_import
