"""Thin WeTrain control-plane adapter for Apple ``MLX`` & ``mlx-lm``.

``MLX`` / ``mlx-lm`` owns the Apple Silicon Metal graph, LoRA/QLoRA layers,
``mlx.optimizers.Optimizer``, and ``mlx_lm.tuner.trainer`` loop.
``MLXLMControlAdapter`` stays strictly thin:
- Normalizes ``mlx-lm`` train/val info dicts (``train_loss``, ``val_loss``,
  ``tokens_per_sec``, ``peak_memory``, ``learning_rate``, ``grad_norm``).
- Binds ``mlx.optimizers.Optimizer.learning_rate`` (supporting Python ``float``,
  ``mlx.core.array`` 0-D scalars, or callable LR schedules).
- Exposes both explicit ``report_mlx_step()`` and ``mlx_lm.tuner.trainer.TrainingCallback``
  hooks (``on_train_loss_report`` / ``on_val_loss_report``).
- Supports ``PreCommitGate`` pre-update spike blocking and ``should_stop``.

Zero optional dependencies required: runs against real Apple Silicon ``mlx``
optimizers as well as lightweight simulated optimizers in CI.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.capabilities import LearningRateBinding
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations._rl_base import (
    BaseRLControlAdapter,
    make_callable_lr_binding,
    normalize_aliased_metrics,
)

_MLX_METRIC_ALIASES: dict[str, str] = {
    "train_loss": "loss",
    "loss": "loss",
    "val_loss": "val_loss",
    "learning_rate": "learning_rate",
    "lr": "learning_rate",
    "grad_norm": "grad_norm",
    "kl": "kl",
    "kl_loss": "kl",
    "tokens_per_sec": "throughput_tps",
    "trained_tokens": "trained_tokens",
    "peak_memory": "peak_mem_gb",
}


def normalize_mlx_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric metrics from an MLX / ``mlx-lm`` report dict plus aliases."""
    coerced: dict[str, Any] = {}
    for k, v in raw_metrics.items():
        if hasattr(v, "item") and callable(v.item):
            try:
                coerced[k] = float(v.item())
                continue
            except Exception:
                pass
        coerced[k] = v
    return normalize_aliased_metrics(coerced, _MLX_METRIC_ALIASES)


def _read_mlx_lr(optimizer: Any) -> float:
    raw_lr = getattr(optimizer, "learning_rate", None)
    if callable(raw_lr):
        step = getattr(optimizer, "step", 0)
        raw_lr = raw_lr(step)
    if raw_lr is None:
        raise ValueError("MLX optimizer learning_rate is None")
    if hasattr(raw_lr, "item") and callable(raw_lr.item):
        val = float(raw_lr.item())
    else:
        val = float(raw_lr)
    if not isfinite(val):
        raise ValueError(f"MLX optimizer learning_rate must be finite, got {raw_lr!r}")
    return val


def _write_mlx_lr(optimizer: Any, new_lr: float) -> None:
    val = float(new_lr)
    # Real mlx.optimizers.Optimizer stores learning_rate as float or 0-D mx.array;
    # assigning float is natively accepted by mlx.optimizers.Optimizer.learning_rate setter.
    optimizer.learning_rate = val


def mlx_optimizer_lr_binding(optimizer: Any) -> LearningRateBinding:
    """Bind an ``mlx.optimizers.Optimizer`` (or duck-typed equivalent) for governed LR sync."""
    if not hasattr(optimizer, "learning_rate"):
        raise TypeError("MLX optimizer must expose a 'learning_rate' attribute")
    return make_callable_lr_binding(
        lambda: _read_mlx_lr(optimizer),
        lambda v: _write_mlx_lr(optimizer, v),
        label="mlx_lm",
    )


class MLXLMControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter & ``mlx-lm`` TrainingCallback."""

    METRIC_ALIASES = _MLX_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "mlx_lm"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any = None,
        learning_rate: float | None = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
        collapse_monitor: CollapseSpectralMonitor | None = None,
    ) -> None:
        lr_getter = None
        lr_setter = None
        bound_optimizer = optimizer
        if optimizer is not None and hasattr(optimizer, "learning_rate") and not hasattr(optimizer, "param_groups"):
            binding = mlx_optimizer_lr_binding(optimizer)
            lr_getter = binding.read
            lr_setter = binding.write
            bound_optimizer = None
        super().__init__(
            bridge,
            optimizer=bound_optimizer,
            learning_rate=learning_rate,
            lr_getter=lr_getter,
            lr_setter=lr_setter,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            collapse_monitor=collapse_monitor,
        )
        self._step_counter = 0

    def report_mlx_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> Any:
        """Report one MLX / ``mlx-lm`` training step to WeTrain and sync governed LR."""
        self._step_counter = max(self._step_counter, int(step))
        return self._report_rl_step(normalize_mlx_metrics(raw_metrics), step=step)

    # Native mlx_lm.tuner.trainer.TrainingCallback protocol hooks:
    def on_train_loss_report(self, train_info: Mapping[str, Any]) -> None:
        """Hook compatible with ``mlx_lm.tuner.trainer.TrainingCallback``."""
        step = int(train_info.get("iteration", self._step_counter + 1))
        self.report_mlx_step(train_info, step=step)

    def on_val_loss_report(self, val_info: Mapping[str, Any]) -> None:
        """Hook compatible with ``mlx_lm.tuner.trainer.TrainingCallback``."""
        step = int(val_info.get("iteration", max(1, self._step_counter)))
        self.report_mlx_step(val_info, step=step)


def build_mlx_lm_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    learning_rate: float | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> MLXLMControlAdapter:
    """Factory helper for :class:`MLXLMControlAdapter`."""
    return MLXLMControlAdapter(
        bridge,
        optimizer=optimizer,
        learning_rate=learning_rate,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
        collapse_monitor=collapse_monitor,
    )


__all__ = [
    "MLXLMControlAdapter",
    "build_mlx_lm_adapter",
    "mlx_optimizer_lr_binding",
    "normalize_mlx_metrics",
]
