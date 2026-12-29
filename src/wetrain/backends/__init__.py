"""Deprecated compatibility package for pre-consolidation backend imports.

All implementations now live in canonical domain packages:

- tracking and multi-objective optimization: ``wetrain.ops``
- action registry and RL loop support: ``wetrain.orchestration``
- memory compression: ``wetrain.memory.compression``
- Torch runtime, adapters, transport, and multi-GPU helpers: ``wetrain.torch``

This package remains as a non-breaking compatibility layer. Exports are loaded
lazily so lightweight control-plane usage does not require optional Torch or
tracking dependencies.
"""

from __future__ import annotations

from typing import Any

from ..ops._deprecation import warn_compatibility_package_import

_LAZY_EXPORTS: dict[str, str] = {
    # Transport
    "TorchDistributedTransport": "wetrain.torch.torch_distributed",
    # Components
    "SampleWeightFn": "wetrain.torch.torch_adapter",
    "DataStateProvider": "wetrain.torch.data_state",
    "GeneratorStateBundle": "wetrain.torch.data_state",
    "TorchComponents": "wetrain.torch.torch_adapter",
    "_move_batch_to_device": "wetrain.torch.torch_utils",
    "_batch_size": "wetrain.torch.torch_utils",
    "_gradient_norm": "wetrain.torch.torch_utils",
    "_parameter_norm": "wetrain.torch.torch_utils",
    "_activation_mean": "wetrain.torch.torch_utils",
    # Adapter
    "TorchRuntimeAdapter": "wetrain.torch.torch_adapter",
    # Experiment
    "TorchExperiment": "wetrain.torch.torch_backend",
    # Tracking
    "BaseTracker": "wetrain.ops.tracking",
    "WandBTracker": "wetrain.ops.tracking",
    "TensorBoardTracker": "wetrain.ops.tracking",
    "SwanLabTracker": "wetrain.ops.tracking",
    "TrackerHub": "wetrain.ops.tracking",
    # Action Registry
    "ActionRegistry": "wetrain.orchestration.action_registry",
    "ActionSpec": "wetrain.orchestration.action_registry",
    # Multi-GPU
    "MultiGPUConfig": "wetrain.torch.multi_gpu",
    "FSDPSetupConfig": "wetrain.torch.multi_gpu",
    "setup_ddp": "wetrain.torch.multi_gpu",
    "setup_fsdp": "wetrain.torch.multi_gpu",
    "cleanup_ddp": "wetrain.torch.multi_gpu",
    # RL Loop
    "RLTrainingLoop": "wetrain.orchestration.rl_loop",
    "RewardFunction": "wetrain.orchestration.rl_loop",
    "ActionMapping": "wetrain.orchestration.rl_loop",
    # Memory Compression
    "CompressedMemory": "wetrain.memory.compression",
    "MemoryCompressor": "wetrain.memory.compression",
    # Multi-Objective Optimization
    "MultiObjectiveOptimizer": "wetrain.ops.multi_objective",
    "MultiObjectiveResult": "wetrain.ops.multi_objective",
    "ObjectiveSpec": "wetrain.ops.multi_objective",
    "ScalarizationStrategy": "wetrain.ops.multi_objective",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = sorted(_LAZY_EXPORTS)


warn_compatibility_package_import(
    "wetrain.backends",
    "use canonical domain modules under wetrain.ops, wetrain.orchestration, wetrain.memory, or wetrain.torch instead.",
)
