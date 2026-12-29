"""Thin WeTrain control-plane adapter for ByteDance ``verl`` (RayPPO / GRPO / DAPO)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.capabilities import LearningRateBinding
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import (
    BaseRLControlAdapter,
    make_callable_lr_binding,
    normalize_aliased_metrics,
)
from wetrain.orchestration.rlvr_trust_region import AdaptiveKLLRController

_VERL_METRIC_ALIASES: dict[str, str] = {
    "actor/pg_loss": "loss",
    "actor/kl_loss": "kl",
    "actor/entropy": "entropy",
    "critic/score/mean": "reward",
    "critic/rewards/mean": "reward",
    "response_length/mean": "mean_response_tokens",
    "actor/grad_norm": "grad_norm",
}


def normalize_verl_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a ``verl`` step dict plus canonical aliases."""
    return normalize_aliased_metrics(raw_metrics, _VERL_METRIC_ALIASES)


def verl_config_lr_binding(
    get_lr: Callable[[], float],
    set_lr: Callable[[float], None],
) -> LearningRateBinding:
    """Bind a Ray/verl LR getter & setter pair for governed LR write-back."""
    return make_callable_lr_binding(get_lr, set_lr, label="verl")


class VeRLControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ``verl`` RLVR / PPO / GRPO loops."""

    METRIC_ALIASES = _VERL_METRIC_ALIASES
    DEFAULT_LR = 1e-6
    FRAMEWORK_LABEL = "verl"

    def report_verl_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one ``verl`` training step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_verl_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
    trust_region: AdaptiveKLLRController | None = None,
) -> VeRLControlAdapter:
    """Factory helper for :class:`VeRLControlAdapter`."""
    return VeRLControlAdapter(
        bridge,
        optimizer=optimizer,
        learning_rate=learning_rate,
        lr_getter=lr_getter,
        lr_setter=lr_setter,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
        collapse_monitor=collapse_monitor,
        trust_region=trust_region,
    )


__all__ = [
    "VeRLControlAdapter",
    "build_verl_adapter",
    "normalize_verl_metrics",
    "verl_config_lr_binding",
]
