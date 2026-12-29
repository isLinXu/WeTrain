"""Compatibility re-export shim for wetrain.core.state_layers."""

from __future__ import annotations

from .core.state_layers import (
    DATA_FIELDS,
    DIAGNOSTICS_FIELDS,
    METRICS_FIELDS,
    OPTIMIZATION_FIELDS,
    REPRESENTATION_FIELDS,
    RUNTIME_FIELDS,
    FieldType,
    Numeric,
    NumericNoBool,
    TypedLayer,
    create_data_layer,
    create_diagnostics_layer,
    create_layer,
    create_metrics_layer,
    create_optimization_layer,
    create_representation_layer,
    create_runtime_layer,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "DATA_FIELDS",
    "DIAGNOSTICS_FIELDS",
    "FieldType",
    "METRICS_FIELDS",
    "Numeric",
    "NumericNoBool",
    "OPTIMIZATION_FIELDS",
    "REPRESENTATION_FIELDS",
    "RUNTIME_FIELDS",
    "TypedLayer",
    "create_data_layer",
    "create_diagnostics_layer",
    "create_layer",
    "create_metrics_layer",
    "create_optimization_layer",
    "create_representation_layer",
    "create_runtime_layer",
]

_warn_flat_shim_import("wetrain.state_layers", "wetrain.core.state_layers")
del _warn_flat_shim_import
