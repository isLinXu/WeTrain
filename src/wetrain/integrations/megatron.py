"""Thin WeTrain control-plane adapter for NVIDIA ``Megatron-LM`` / ``NeMo``.

``Megatron-LM`` owns the 3D/4D distributed training loop, pipeline/tensor
parallelism, and native checkpoints. ``MegatronControlAdapter`` stays strictly
thin: normalize Megatron iteration metrics (``lm loss``, ``grad-norm``,
``skipped-iter``, ``loss-scale``) -> delegate to :class:`BaseRLControlAdapter`
-> governed LR sync -> optional ``PreCommitGate`` -> respect ``should_stop``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_MEGATRON_METRIC_ALIASES: dict[str, str] = {
    "lm loss": "loss",
    "lm_loss": "loss",
    "grad-norm": "grad_norm",
    "grad_norm": "grad_norm",
    "learning-rate": "learning_rate",
    "loss-scale": "loss_scale",
    "skipped-iter": "skipped_iter",
    "elapsed time per iteration (ms)": "step_time_ms",
    "throughput per GPU (TFLOP/s/GPU)": "tflops_per_gpu",
}


def normalize_megatron_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a Megatron-LM iteration dict plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _MEGATRON_METRIC_ALIASES)


class MegatronControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for NVIDIA Megatron-LM / NeMo loops."""

    METRIC_ALIASES = _MEGATRON_METRIC_ALIASES
    DEFAULT_LR = 1.5e-4
    FRAMEWORK_LABEL = "megatron"

    def report_megatron_iteration(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        iteration: int,
    ) -> Any:
        """Report one Megatron-LM iteration to WeTrain and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=iteration)


def build_megatron_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> MegatronControlAdapter:
    """Factory helper for :class:`MegatronControlAdapter`."""
    return MegatronControlAdapter(
        bridge,
        optimizer=optimizer,
        learning_rate=learning_rate,
        lr_getter=lr_getter,
        lr_setter=lr_setter,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "MegatronControlAdapter",
    "build_megatron_adapter",
    "normalize_megatron_metrics",
]
