"""Thin WeTrain control-plane adapter for Google ``Tunix`` (JAX/TPU Post-Training).

``Tunix`` provides JAX/Flax NNX/Optax SFT, DPO, and GRPO post-training on
TPU/GPU clusters. ``TunixControlAdapter`` stays strictly thin:
- Normalizes Tunix/JAX metrics (``train/loss``, ``train/kl``, ``train/entropy``,
  ``train/reward_mean``, ``train/grad_norm``) -> ``PreCommitGate`` &
  ``CollapseSpectralMonitor`` -> governed LR via ``lr_getter`` / ``lr_setter``
  (e.g. ``optax.inject_hyperparams``) -> ``should_stop``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_TUNIX_METRIC_ALIASES: dict[str, str] = {
    "train/loss": "loss",
    "grpo/loss": "loss",
    "dpo/loss": "loss",
    "train/kl": "kl",
    "grpo/kl": "kl",
    "train/entropy": "entropy",
    "train/reward_mean": "reward",
    "grpo/reward_mean": "reward",
    "train/grad_norm": "grad_norm",
}


def normalize_tunix_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a Tunix JAX post-training step."""
    return normalize_aliased_metrics(raw_metrics, _TUNIX_METRIC_ALIASES)


class TunixControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for Google ``Tunix`` (JAX GRPO/DPO/SFT)."""

    METRIC_ALIASES = _TUNIX_METRIC_ALIASES
    DEFAULT_LR = 1e-5
    FRAMEWORK_LABEL = "tunix"

    def report_tunix_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one Tunix post-training step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_tunix_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> TunixControlAdapter:
    """Factory helper for :class:`TunixControlAdapter`."""
    return TunixControlAdapter(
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
    "TunixControlAdapter",
    "build_tunix_adapter",
    "normalize_tunix_metrics",
]
