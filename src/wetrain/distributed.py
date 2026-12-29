"""Compatibility re-export shim for wetrain.torch.distributed."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.distributed import (
    DistributedAggregationConfig,
    DistributedRunResult,
    MetricDivergence,
    RankResult,
    _aggregate_metrics,
    _compute_histograms,
    _detect_divergences,
    run_distributed_spec,
)

__all__ = [
    "DistributedAggregationConfig",
    "DistributedRunResult",
    "MetricDivergence",
    "RankResult",
    "_aggregate_metrics",
    "_compute_histograms",
    "_detect_divergences",
    "run_distributed_spec",
]

_warn_flat_shim_import("wetrain.distributed", "wetrain.torch.distributed")
del _warn_flat_shim_import
