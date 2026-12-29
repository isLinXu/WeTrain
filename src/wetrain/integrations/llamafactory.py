"""LLaMA-Factory / HuggingFace Trainer-style callback adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.bridge import GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from ._work_units import StepDataExtractor
from .hf_trainer import (
    HFTrainerWeTrainCallback,
    attach_hf_trainer_callback,
    build_hf_trainer_callback,
)


@dataclass
class LLaMAFactoryWeTrainCallback(HFTrainerWeTrainCallback):
    framework: str = "llamafactory"


def build_llamafactory_callback(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    log_every: int = 1,
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> Any:
    """Build a WeTrain callback tagged for LLaMA-Factory / HF Trainer."""
    return build_hf_trainer_callback(
        bridge,
        optimizer=optimizer,
        control_bindings=control_bindings,
        apply_learning_rate=apply_learning_rate,
        log_every=log_every,
        framework="llamafactory",
        work_unit_extractor=work_unit_extractor,
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )


__all__ = [
    "LLaMAFactoryWeTrainCallback",
    "attach_hf_trainer_callback",
    "build_llamafactory_callback",
]
