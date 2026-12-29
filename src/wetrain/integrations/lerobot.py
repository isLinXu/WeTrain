"""Thin WeTrain control-plane adapter for HuggingFace ``LeRobot`` (VLA / Embodied AI).

``LeRobot`` owns the robot policy training loop (ACT / Diffusion Policy / Pi0),
video/action dataloaders, and simulation rollout evaluation. ``LeRobotControlAdapter``
stays strictly thin: normalize training & periodic simulation metrics (``loss``,
``grad_norm``, ``eval/pc_success``, ``eval/avg_sum_reward``) -> governed LR sync
-> optional ``PreCommitGate`` -> respect ``should_stop``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_LEROBOT_METRIC_ALIASES: dict[str, str] = {
    "loss": "loss",
    "l1_loss": "loss",
    "mse_loss": "loss",
    "grad_norm": "grad_norm",
    "lr": "learning_rate",
    "eval/pc_success": "eval_success_rate",
    "pc_success": "eval_success_rate",
    "eval/avg_sum_reward": "reward",
    "avg_sum_reward": "reward",
    "eval/avg_max_reward": "max_reward",
}


def normalize_lerobot_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a LeRobot train/eval log plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _LEROBOT_METRIC_ALIASES)


class LeRobotControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for LeRobot embodied AI / VLA policy training."""

    METRIC_ALIASES = _LEROBOT_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "lerobot"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        super().__init__(
            bridge,
            optimizer=optimizer,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            use_internal_lr_fallback=False,
        )

    def report_lerobot_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one LeRobot train or periodic sim-eval step and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=step)


def build_lerobot_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> LeRobotControlAdapter:
    """Factory helper for :class:`LeRobotControlAdapter`."""
    return LeRobotControlAdapter(
        bridge,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "LeRobotControlAdapter",
    "build_lerobot_adapter",
    "normalize_lerobot_metrics",
]
