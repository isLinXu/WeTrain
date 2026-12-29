"""Thin WeTrain control-plane adapter for ``Ray Train`` (``TorchTrainer``).

``Ray Train`` owns elastic multi-node worker orchestration, fault-tolerant
restarts, and ``ray.train.report(metrics, checkpoint=...)``.
``RayTrainControlAdapter`` stays strictly thin:
- Normalizes worker step metrics -> ``PreCommitGate`` -> governed LR sync -> ``should_stop``.
- Optionally forwards enriched metrics (including governed ``wetrain/lr``) to a
  ``ray.train.report`` callable without requiring ``ray`` at import time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_RAY_TRAIN_METRIC_ALIASES: dict[str, str] = {
    "train_loss": "loss",
    "training_loss": "loss",
    "grad_norm": "grad_norm",
    "global_grad_norm": "grad_norm",
    "kl_loss": "kl",
    "eval_loss": "eval_loss",
    "mean_reward": "reward",
}


def normalize_ray_train_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a Ray Train worker step."""
    return normalize_aliased_metrics(raw_metrics, _RAY_TRAIN_METRIC_ALIASES)


class RayTrainControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for Ray Train worker loops."""

    METRIC_ALIASES = _RAY_TRAIN_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "ray_train"

    def report_ray_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        checkpoint: Any = None,
        ray_report_fn: Callable[..., Any] | None = None,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one Ray Train step to WeTrain, sync LR, and optionally forward to ``ray.train.report``."""
        result = self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )
        if ray_report_fn is not None:
            enriched = dict(raw_metrics)
            if self.current_lr is not None:
                enriched["wetrain/lr"] = self.current_lr
            enriched["wetrain/should_stop"] = float(1.0 if self.should_stop else 0.0)
            if checkpoint is not None:
                ray_report_fn(enriched, checkpoint=checkpoint)
            else:
                ray_report_fn(enriched)
        return result


def build_ray_train_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> RayTrainControlAdapter:
    """Factory helper for :class:`RayTrainControlAdapter`."""
    return RayTrainControlAdapter(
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
    "RayTrainControlAdapter",
    "build_ray_train_adapter",
    "normalize_ray_train_metrics",
]
