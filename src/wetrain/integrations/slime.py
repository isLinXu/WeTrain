"""Thin WeTrain control-plane adapter for ``slime`` (SGLang + Megatron RL).

``slime`` decouples SGLang rollout engines from Megatron-LM actor/critic
training for large-scale asynchronous Agentic RL. ``SlimeControlAdapter`` stays
strictly thin:
- Normalizes slime metrics (``train/pg_loss``, ``train/kl_loss``,
  ``train/entropy``, ``rollout/reward_mean``, ``train/grad_norm``,
  ``rollout/staleness``) -> ``PreCommitGate`` & ``CollapseSpectralMonitor``
  -> governed LR sync -> ``should_stop``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_SLIME_METRIC_ALIASES: dict[str, str] = {
    "train/pg_loss": "loss",
    "train/loss": "loss",
    "train/kl_loss": "kl",
    "train/kl": "kl",
    "train/entropy": "entropy",
    "train/grad_norm": "grad_norm",
    "rollout/reward_mean": "reward",
    "rollout/response_length_mean": "mean_response_tokens",
    "rollout/staleness": "policy_staleness",
}


def normalize_slime_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a slime RL step plus canonical aliases."""
    return normalize_aliased_metrics(raw_metrics, _SLIME_METRIC_ALIASES)


class SlimeControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ``slime`` (SGLang RL) loops."""

    METRIC_ALIASES = _SLIME_METRIC_ALIASES
    DEFAULT_LR = 1e-6
    FRAMEWORK_LABEL = "slime"

    def report_slime_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one slime actor step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_slime_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> SlimeControlAdapter:
    """Factory helper for :class:`SlimeControlAdapter`."""
    return SlimeControlAdapter(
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
    "SlimeControlAdapter",
    "build_slime_adapter",
    "normalize_slime_metrics",
]
