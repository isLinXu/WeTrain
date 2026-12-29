"""Compatibility re-export shim for wetrain.core.event_stream."""

from __future__ import annotations

from .core.event_stream import (
    CallbackSubscriber,
    EventStream,
    EventSubscriber,
    QueueSubscriber,
    TypedEventSubscriber,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "CallbackSubscriber",
    "EventStream",
    "EventSubscriber",
    "QueueSubscriber",
    "TypedEventSubscriber",
]

_warn_flat_shim_import("wetrain.event_stream", "wetrain.core.event_stream")
del _warn_flat_shim_import
