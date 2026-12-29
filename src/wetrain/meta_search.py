"""Compatibility re-export shim for wetrain.ops.meta_search."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.meta_search import (
    BayesianSearchStrategy,
    run_bayesian_spec_search,
)

__all__ = [
    "BayesianSearchStrategy",
    "run_bayesian_spec_search",
]

_warn_flat_shim_import("wetrain.meta_search", "wetrain.ops.meta_search")
del _warn_flat_shim_import
