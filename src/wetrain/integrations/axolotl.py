"""Thin WeTrain control-plane callback for ``Axolotl`` YAML-driven LLM fine-tuning.

``Axolotl`` builds on HuggingFace ``Trainer`` / ``TRL`` / DeepSpeed / FSDP.
``AxolotlControlCallback`` subclasses :class:`TRLControlCallback` so users can
drop it directly into Axolotl plugin callbacks with governed LR write-back,
``PreCommitGate`` evaluation, and ``control.should_training_stop`` propagation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations.trl import TRLControlCallback, normalize_trl_metrics


def normalize_axolotl_metrics(logs: Mapping[str, Any]) -> dict[str, float]:
    """Normalize Axolotl / HF Trainer log dicts using canonical WeTrain aliases."""
    return normalize_trl_metrics(logs)


class AxolotlControlCallback(TRLControlCallback):
    """Thin WeTrain control-plane callback for Axolotl SFT / DPO / GRPO runs."""


def build_axolotl_callback(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> AxolotlControlCallback:
    """Factory helper for :class:`AxolotlControlCallback`."""
    return AxolotlControlCallback(
        bridge,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "AxolotlControlCallback",
    "build_axolotl_callback",
    "normalize_axolotl_metrics",
]
