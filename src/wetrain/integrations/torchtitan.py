"""Thin WeTrain control-plane adapter for PyTorch ``TorchTitan`` (FSDP2/TP/PP/DCP).

``TorchTitan`` owns the native PyTorch distributed pretraining loop, parallel
meshes, and DCP checkpoints. ``TorchTitanControlAdapter`` stays strictly thin:
normalize TorchTitan step metrics -> governed LR sync across a single optimizer
or TorchTitan's ``OptimizersContainer`` -> optional ``PreCommitGate`` -> respect
``should_stop``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.capabilities import LearningRateBinding
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import (
    BaseRLControlAdapter,
    make_callable_lr_binding,
    normalize_aliased_metrics,
)

_TORCHTITAN_METRIC_ALIASES: dict[str, str] = {
    "loss_metrics/global_avg_loss": "loss",
    "loss_metrics/global_max_loss": "max_loss",
    "grad_norm": "grad_norm",
    "throughput/wps": "throughput_wps",
    "throughput/mfu": "mfu",
    "memory/max_active(GiB)": "max_mem_gib",
}


def normalize_torchtitan_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a TorchTitan step log plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _TORCHTITAN_METRIC_ALIASES)


def _optimizers_container_lr_binding(container: Any) -> LearningRateBinding:
    """Bind a TorchTitan ``OptimizersContainer`` (exposing ``.optimizers``) for LR sync."""
    sub_opts = list(getattr(container, "optimizers", []))
    if not sub_opts:
        raise ValueError("TorchTitan OptimizersContainer has no sub-optimizers")

    def _read() -> float:
        return float(sub_opts[0].param_groups[0]["lr"])

    def _write(new_lr: float) -> None:
        val = float(new_lr)
        for opt in sub_opts:
            for group in opt.param_groups:
                group["lr"] = val

    return make_callable_lr_binding(_read, _write, label="torchtitan")


class TorchTitanControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for PyTorch TorchTitan pretraining loops."""

    METRIC_ALIASES = _TORCHTITAN_METRIC_ALIASES
    DEFAULT_LR = 3e-4
    FRAMEWORK_LABEL = "torchtitan"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any = None,
        optimizers_container: Any = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        lr_getter = None
        lr_setter = None
        if optimizers_container is not None:
            binding = _optimizers_container_lr_binding(optimizers_container)
            lr_getter = binding.read
            lr_setter = binding.write
            optimizer = None
        super().__init__(
            bridge,
            optimizer=optimizer,
            lr_getter=lr_getter,
            lr_setter=lr_setter,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            use_internal_lr_fallback=False,
        )

    def report_torchtitan_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one TorchTitan training step to WeTrain and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=step)


def build_torchtitan_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    optimizers_container: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> TorchTitanControlAdapter:
    """Factory helper for :class:`TorchTitanControlAdapter`."""
    return TorchTitanControlAdapter(
        bridge,
        optimizer=optimizer,
        optimizers_container=optimizers_container,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "TorchTitanControlAdapter",
    "build_torchtitan_adapter",
    "normalize_torchtitan_metrics",
]
