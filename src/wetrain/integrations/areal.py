"""Thin WeTrain control-plane adapter for Ant Group ``AReaL`` (Async RL).

``AReaL`` owns decoupled asynchronous rollout workers, replay buffers, and
distributed actor updates. Asynchronous RL is especially vulnerable to
off-policy staleness drift and entropy collapse; ``AReaLControlAdapter`` stays
strictly thin: normalize AReaL metrics (``actor/loss``, ``actor/kl``,
``actor/entropy``, ``staleness/mean``, ``rollout/reward_mean``) -> governed LR
sync -> ``PreCommitGate`` & ``CollapseSpectralMonitor`` -> respect ``should_stop``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_AREAL_METRIC_ALIASES: dict[str, str] = {
    "actor/loss": "loss",
    "actor/pg_loss": "loss",
    "actor/kl": "kl",
    "actor/kl_loss": "kl",
    "actor/entropy": "entropy",
    "rollout/reward_mean": "reward",
    "rollout/length_mean": "mean_response_tokens",
    "staleness/mean": "policy_staleness",
    "actor/grad_norm": "grad_norm",
}


def normalize_areal_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from an AReaL async RL log plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _AREAL_METRIC_ALIASES)


class AReaLControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ``AReaL`` asynchronous RL loops."""

    METRIC_ALIASES = _AREAL_METRIC_ALIASES
    DEFAULT_LR = 1e-6
    FRAMEWORK_LABEL = "areal"

    def report_areal_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one AReaL async actor step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_areal_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> AReaLControlAdapter:
    """Factory helper for :class:`AReaLControlAdapter`."""
    return AReaLControlAdapter(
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
    "AReaLControlAdapter",
    "build_areal_adapter",
    "normalize_areal_metrics",
]
