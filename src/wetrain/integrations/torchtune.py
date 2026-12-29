"""Thin WeTrain control-plane adapter for PyTorch ``torchtune`` recipes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_TORCHTUNE_METRIC_ALIASES: dict[str, str] = {
    "loss": "loss",
    "kl": "kl",
    "kl_loss": "kl",
    "grad_norm": "grad_norm",
    "rewards/chosen": "dpo/chosen_reward",
    "rewards/rejected": "dpo/rejected_reward",
    "rewards/margins": "dpo/margin",
    "rewards/accuracies": "dpo/accuracy",
    "tokens_per_second_per_gpu": "throughput_tps",
}


def normalize_torchtune_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a ``torchtune`` recipe log plus canonical aliases."""
    return normalize_aliased_metrics(raw_metrics, _TORCHTUNE_METRIC_ALIASES)


class TorchTuneControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ``torchtune`` SFT / DPO / RL recipes."""

    METRIC_ALIASES = _TORCHTUNE_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "torchtune"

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

    def report_recipe_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one ``torchtune`` recipe step to WeTrain and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=step)


def build_torchtune_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> TorchTuneControlAdapter:
    """Factory helper for :class:`TorchTuneControlAdapter`."""
    return TorchTuneControlAdapter(
        bridge,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "TorchTuneControlAdapter",
    "build_torchtune_adapter",
    "normalize_torchtune_metrics",
]
