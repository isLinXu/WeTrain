"""PyTorch managed runtime, codecs, distributed launchers, DeepSpeed, and loss strategies.

All exports are lazily loaded via PEP 562 ``__getattr__`` so core WeTrain
remains importable without PyTorch installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .data_state import DataStateProvider, GeneratorStateBundle
    from .distributed import DistributedAggregationConfig, DistributedRunResult, run_distributed_spec
    from .loss_strategy import ClippedLossStrategy, FocalWeightedLossStrategy, LossStrategy
    from .multi_gpu import FSDPSetupConfig, MultiGPUConfig, cleanup_ddp, setup_ddp, setup_fsdp
    from .torch_adapter import TorchComponents, TorchRuntimeAdapter
    from .torch_backend import TorchExperiment

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DataStateProvider": (".data_state", "DataStateProvider"),
    "GeneratorStateBundle": (".data_state", "GeneratorStateBundle"),
    "DistributedAggregationConfig": (".distributed", "DistributedAggregationConfig"),
    "DistributedRunResult": (".distributed", "DistributedRunResult"),
    "run_distributed_spec": (".distributed", "run_distributed_spec"),
    "ClippedLossStrategy": (".loss_strategy", "ClippedLossStrategy"),
    "FocalWeightedLossStrategy": (".loss_strategy", "FocalWeightedLossStrategy"),
    "LossStrategy": (".loss_strategy", "LossStrategy"),
    "TorchComponents": (".torch_adapter", "TorchComponents"),
    "TorchRuntimeAdapter": (".torch_adapter", "TorchRuntimeAdapter"),
    "TorchExperiment": (".torch_backend", "TorchExperiment"),
    "MultiGPUConfig": (".multi_gpu", "MultiGPUConfig"),
    "FSDPSetupConfig": (".multi_gpu", "FSDPSetupConfig"),
    "setup_ddp": (".multi_gpu", "setup_ddp"),
    "setup_fsdp": (".multi_gpu", "setup_fsdp"),
    "cleanup_ddp": (".multi_gpu", "cleanup_ddp"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(import_module(mod_name, __name__), attr)
    globals()[name] = value
    return value
