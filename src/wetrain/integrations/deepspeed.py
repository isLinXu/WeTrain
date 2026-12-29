"""Thin WeTrain control-plane adapter for native ``DeepSpeedEngine`` loops.

``DeepSpeed`` owns ZeRO partitioning, gradient accumulation, dynamic loss
scaling, and ``save_checkpoint`` / ``load_checkpoint``. ``DeepSpeedControlAdapter``
stays strictly thin: normalize step metrics -> governed LR sync via
``engine.optimizer`` (or explicit ``optimizer``) -> optional ``PreCommitGate`` ->
respect ``should_stop``.

Scope note: this adapter provides control-plane governance over a user-owned
DeepSpeed loop; it does not claim multi-node ZeRO Stage 2/3 production
certification without host-side DeepSpeed cluster runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_DEEPSPEED_METRIC_ALIASES: dict[str, str] = {
    "train_loss": "loss",
    "loss": "loss",
    "grad_norm": "grad_norm",
    "global_grad_norm": "grad_norm",
    "lr": "learning_rate",
    "learning_rate": "learning_rate",
    "overflow": "overflow",
    "skipped_steps": "skipped_steps",
    "samples_per_sec": "throughput_sps",
}


def normalize_deepspeed_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a DeepSpeed step dict plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _DEEPSPEED_METRIC_ALIASES)


def _resolve_deepspeed_optimizer(engine: Any, optimizer: Any) -> Any:
    if optimizer is not None:
        return optimizer
    if engine is not None:
        eng_opt = getattr(engine, "optimizer", None)
        if eng_opt is not None:
            return eng_opt
    return None


class DeepSpeedControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for native ``DeepSpeedEngine`` loops."""

    METRIC_ALIASES = _DEEPSPEED_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "deepspeed"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        engine: Any = None,
        optimizer: Any = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        self.engine = engine
        resolved_opt = _resolve_deepspeed_optimizer(engine, optimizer)
        super().__init__(
            bridge,
            optimizer=resolved_opt,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            use_internal_lr_fallback=False,
        )

    def report_deepspeed_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one DeepSpeed step to WeTrain and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=step)


def build_deepspeed_adapter(
    bridge: GenericTrainingBridge,
    *,
    engine: Any = None,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> DeepSpeedControlAdapter:
    """Factory helper for :class:`DeepSpeedControlAdapter`."""
    return DeepSpeedControlAdapter(
        bridge,
        engine=engine,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "DeepSpeedControlAdapter",
    "build_deepspeed_adapter",
    "normalize_deepspeed_metrics",
]
