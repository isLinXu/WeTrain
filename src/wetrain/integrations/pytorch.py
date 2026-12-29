"""Native PyTorch training-loop adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..core.bridge import GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from .foreign import ForeignTrainerAdapter


class PyTorchLoopAdapter(ForeignTrainerAdapter):
    """ForeignTrainerAdapter preset for hand-written PyTorch loops."""

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any | None = None,
        apply_learning_rate: bool = True,
        control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
        distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
        distributed_metric_reducer_id: str | None = None,
    ) -> None:
        super().__init__(
            bridge=bridge,
            optimizer=optimizer,
            control_bindings=control_bindings or {},
            apply_learning_rate=apply_learning_rate,
            capability_name="pytorch-loop",
            distributed_metric_reducer=distributed_metric_reducer,
            distributed_metric_reducer_id=distributed_metric_reducer_id,
        )

    def report_step(self, metrics, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.setdefault("framework", "pytorch")
        return super().report_step(metrics, **kwargs)
