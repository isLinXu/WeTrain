"""Thin WeTrain control-plane adapter for ``OpenRLHF`` (Ray + vLLM + DeepSpeed RLHF)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_OPENRLHF_METRIC_ALIASES: dict[str, str] = {
    "policy_loss": "loss",
    "gpt_loss": "loss",
    "kl": "kl",
    "kl_mean": "kl",
    "reward": "reward",
    "return": "reward",
    "entropy_loss": "entropy",
    "response_length": "mean_response_tokens",
    "grad_norm": "grad_norm",
}


def normalize_openrlhf_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from an OpenRLHF step log plus canonical aliases."""
    return normalize_aliased_metrics(raw_metrics, _OPENRLHF_METRIC_ALIASES)


class OpenRLHFControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for OpenRLHF PPO / GRPO / REINFORCE++ loops."""

    METRIC_ALIASES = _OPENRLHF_METRIC_ALIASES
    DEFAULT_LR = 5e-7
    FRAMEWORK_LABEL = "openrlhf"

    def report_openrlhf_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one OpenRLHF training step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_openrlhf_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> OpenRLHFControlAdapter:
    """Factory helper for :class:`OpenRLHFControlAdapter`."""
    return OpenRLHFControlAdapter(
        bridge,
        optimizer=optimizer,
        learning_rate=learning_rate,
        lr_getter=lr_getter,
        lr_setter=lr_setter,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
        collapse_monitor=collapse_monitor,
    )


__all__ = [
    "OpenRLHFControlAdapter",
    "build_openrlhf_adapter",
    "normalize_openrlhf_metrics",
]
