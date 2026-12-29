"""Compatibility re-export shim for wetrain.governance.supervisor."""

from __future__ import annotations

from time import time

from .governance.supervisor import (
    HumanSupervisor,
    ReviewRequest,
    review_request_to_dict,
    update_review_request_context,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "HumanSupervisor",
    "ReviewRequest",
    "review_request_to_dict",
    "time",
    "update_review_request_context",
]

_warn_flat_shim_import("wetrain.supervisor", "wetrain.governance.supervisor")
del _warn_flat_shim_import
