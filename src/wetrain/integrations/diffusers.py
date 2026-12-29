"""Thin WeTrain control-plane adapter for HuggingFace ``Diffusers`` (Flux / SD3 / Wan).

``Diffusers`` + ``Accelerate`` own the diffusion/flow-matching training loop,
VAE/UNet/DiT forward pass, EMA weights, and checkpoints. ``DiffusersControlAdapter``
stays strictly thin: normalize diffusion metrics (``loss``, ``grad_norm``,
``flow_matching_loss``, ``eval/fid``, ``eval/clip_score``) -> governed LR sync
-> optional ``PreCommitGate`` to prevent visual collapse spikes -> respect
``should_stop``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_DIFFUSERS_METRIC_ALIASES: dict[str, str] = {
    "train_loss": "loss",
    "loss": "loss",
    "flow_matching_loss": "loss",
    "snr_weighted_loss": "loss",
    "grad_norm": "grad_norm",
    "lr": "learning_rate",
    "eval/fid": "fid",
    "fid": "fid",
    "eval/clip_score": "clip_score",
    "clip_score": "clip_score",
}


def normalize_diffusers_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from a Diffusers/Accelerate step log plus aliases."""
    return normalize_aliased_metrics(raw_metrics, _DIFFUSERS_METRIC_ALIASES)


class DiffusersControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for Diffusion & Flow-Matching fine-tuning."""

    METRIC_ALIASES = _DIFFUSERS_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "diffusers"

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

    def report_diffusers_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one Diffusers training step to WeTrain and sync governed LR."""
        return self._report_rl_step(raw_metrics, step=step)


def build_diffusers_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> DiffusersControlAdapter:
    """Factory helper for :class:`DiffusersControlAdapter`."""
    return DiffusersControlAdapter(
        bridge,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "DiffusersControlAdapter",
    "build_diffusers_adapter",
    "normalize_diffusers_metrics",
]
