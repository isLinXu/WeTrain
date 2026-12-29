"""Compatibility re-export shim for wetrain.ops.search."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.search import (
    AdaptiveSearchConfig,
    SearchProposal,
    SearchResult,
    SearchRunResult,
    SearchSpace,
    apply_variant,
    propose_adaptive_variants,
    review_search_proposals,
    run_adaptive_spec_search,
    run_spec_search,
)

__all__ = [
    "AdaptiveSearchConfig",
    "SearchProposal",
    "SearchResult",
    "SearchRunResult",
    "SearchSpace",
    "apply_variant",
    "propose_adaptive_variants",
    "review_search_proposals",
    "run_adaptive_spec_search",
    "run_spec_search",
]

_warn_flat_shim_import("wetrain.search", "wetrain.ops.search")
del _warn_flat_shim_import
