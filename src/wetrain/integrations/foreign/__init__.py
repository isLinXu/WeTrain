"""Core ForeignTrainerAdapter sub-package: observe + safe multi-channel write-back.

Decomposed into focused modules:
- ``types``: :class:`AppliedMutation`, ``DEFAULT_SAFE_ACTIONS``, mixin contract
- ``capabilities``: capability declarations, bindings, hooks, native readers
- ``checkpoint``: sidecar checkpoint publish/restore and distributed payload sync
- ``writeback``: governed mutation write-back and native control replay
- ``adapter``: :class:`ForeignTrainerAdapter` step/eval/error/session lifecycle
"""

from __future__ import annotations

from .adapter import ForeignTrainerAdapter
from .types import DEFAULT_SAFE_ACTIONS, AppliedMutation, _WritebackHookChain

__all__ = [
    "AppliedMutation",
    "DEFAULT_SAFE_ACTIONS",
    "ForeignTrainerAdapter",
    "_WritebackHookChain",
]
