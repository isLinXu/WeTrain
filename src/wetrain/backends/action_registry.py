"""Deprecated compatibility re-export shim; use ``wetrain.orchestration.action_registry`` instead."""

from ..orchestration.action_registry import ActionRegistry, ActionSpec

__all__ = [
    'ActionSpec',
    'ActionRegistry',
]
