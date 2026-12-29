"""Compatibility re-export shim for wetrain.ops.spec_runner."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.spec_runner import (
    DATASET_BUILDERS,
    LOSS_BUILDERS,
    MODULE_BUILDERS,
    OPTIMIZER_BUILDERS,
    SCHEDULER_BUILDERS,
    SEQUENTIAL_MODULE_TYPE,
    build_components_from_spec,
    build_dataloader_from_spec,
    build_dataset_from_spec,
    build_loss_from_spec,
    build_model_from_spec,
    build_optimizer_from_parameters,
    build_optimizer_from_spec,
    build_scheduler_from_spec,
    experiment_from_spec,
    register_module_builder,
    run_spec,
    supported_torch_subset,
)

__all__ = [
    "DATASET_BUILDERS",
    "LOSS_BUILDERS",
    "MODULE_BUILDERS",
    "OPTIMIZER_BUILDERS",
    "SCHEDULER_BUILDERS",
    "SEQUENTIAL_MODULE_TYPE",
    "build_components_from_spec",
    "build_dataloader_from_spec",
    "build_dataset_from_spec",
    "build_loss_from_spec",
    "build_model_from_spec",
    "build_optimizer_from_parameters",
    "build_optimizer_from_spec",
    "build_scheduler_from_spec",
    "experiment_from_spec",
    "register_module_builder",
    "run_spec",
    "supported_torch_subset",
]

_warn_flat_shim_import("wetrain.spec_runner", "wetrain.ops.spec_runner")
del _warn_flat_shim_import
