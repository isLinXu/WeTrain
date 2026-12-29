"""Thin WeTrain control-plane adapter for HuggingFace ``Accelerate`` custom loops.

Many open-source LLM, diffusion (Flux/SDXL), and LoRA training scripts use
``accelerate.Accelerator`` directly instead of ``transformers.Trainer``.
``AccelerateControlAdapter`` stays strictly thin:
- Unwraps ``AcceleratedOptimizer`` (or plain PyTorch optimizers) for governed LR sync.
- Normalizes custom loop metrics -> ``PreCommitGate`` -> bridge -> ``should_stop``.
- Never replaces ``accelerator.backward()``, ``accelerator.accumulate()``, or
  ``accelerator.save_state()``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_ACCELERATE_METRIC_ALIASES: dict[str, str] = {
    "train_loss": "loss",
    "step_loss": "loss",
    "grad_norm": "grad_norm",
    "max_grad_norm": "grad_norm",
    "kl_loss": "kl",
    "eval_loss": "eval_loss",
    "samples_per_sec": "throughput",
}


def normalize_accelerate_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from an Accelerate training loop."""
    return normalize_aliased_metrics(raw_metrics, _ACCELERATE_METRIC_ALIASES)


def _unwrap_accelerated_optimizer(optimizer: Any) -> Any:
    """Resolve ``AcceleratedOptimizer`` to an object exposing ``param_groups``."""
    if optimizer is None:
        return None
    if hasattr(optimizer, "param_groups"):
        return optimizer
    inner = getattr(optimizer, "optimizer", None)
    if inner is not None and hasattr(inner, "param_groups"):
        return inner
    return optimizer


class AccelerateControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ``accelerate.Accelerator`` loops."""

    METRIC_ALIASES = _ACCELERATE_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "accelerate"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        accelerator: Any = None,
        optimizer: Any = None,
        learning_rate: float | None = None,
        lr_getter: Callable[[], float] | None = None,
        lr_setter: Callable[[float], None] | None = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
        collapse_monitor: CollapseSpectralMonitor | None = None,
    ) -> None:
        self.accelerator = accelerator
        resolved_opt = _unwrap_accelerated_optimizer(optimizer)
        super().__init__(
            bridge,
            optimizer=resolved_opt,
            learning_rate=learning_rate,
            lr_getter=lr_getter,
            lr_setter=lr_setter,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            collapse_monitor=collapse_monitor,
        )

    @property
    def is_main_process(self) -> bool:
        if self.accelerator is not None and hasattr(self.accelerator, "is_main_process"):
            return bool(self.accelerator.is_main_process)
        return True

    def report_accelerate_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one Accelerate step to WeTrain and sync governed LR."""
        return self._report_rl_step(
            raw_metrics,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )


def build_accelerate_adapter(
    bridge: GenericTrainingBridge,
    *,
    accelerator: Any = None,
    optimizer: Any = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> AccelerateControlAdapter:
    """Factory helper for :class:`AccelerateControlAdapter`."""
    return AccelerateControlAdapter(
        bridge,
        accelerator=accelerator,
        optimizer=optimizer,
        learning_rate=learning_rate,
        lr_getter=lr_getter,
        lr_setter=lr_setter,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
        collapse_monitor=collapse_monitor,
    )


__all__ = [
    "AccelerateControlAdapter",
    "build_accelerate_adapter",
    "normalize_accelerate_metrics",
]
