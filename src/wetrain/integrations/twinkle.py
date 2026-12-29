"""Thin WeTrain control-plane adapter for ModelScope ``Twinkle`` (TaaS / Tinker-compatible).

ModelScope ``Twinkle`` (``modelscope/twinkle``) decouples distributed LLM/MLLM
post-training (Transformers/FSDP2, Megatron/MoE, multi-tenant LoRA Pool) into
Tinker-compatible remote primitives:

- ``training_client.forward_backward(data, loss_fn).result()``
- ``training_client.optim_step(types.AdamParams(learning_rate=...)).result()``
- ``training_client.save_state(name).result()`` / ``load_state(path).result()``

``TwinkleControlAdapter`` sits strictly on the client control plane:
1. Extracts metrics from Twinkle/Tinker ``ForwardBackwardOutput`` & ``OptimStepResponse``.
2. Evaluates :class:`PreCommitGate` *after* ``forward_backward`` and *before* ``optim_step``
   so toxic KL/grad/loss spikes never pollute the remote LoRA adapter weights.
3. Produces governed ``AdamParams`` (compatible with ``tinker.types.AdamParams`` or
   the zero-dependency :class:`TwinkleAdamParams` fallback).
4. Optionally orchestrates ``save_state`` / ``load_state`` Ping-Pong anchors via
   :meth:`TwinkleControlAdapter.run_governed_step`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitDecision, PreCommitGate
from wetrain.integrations._rl_base import BaseRLControlAdapter, normalize_aliased_metrics

_TWINKLE_METRIC_ALIASES: dict[str, str] = {
    "loss:sum": "loss",
    "loss:mean": "loss",
    "train/loss": "loss",
    "train_loss": "loss",
    "pg_loss": "loss",
    "kl:mean": "kl",
    "kl_loss": "kl",
    "dpo/kl_penalty": "kl",
    "actor/kl": "kl",
    "entropy": "entropy",
    "entropy:mean": "entropy",
    "grad_norm": "grad_norm",
    "grad_norm:max": "grad_norm",
    "grad_norm:mean": "grad_norm",
    "global_grad_norm": "grad_norm",
    "reward:mean": "reward",
    "reward_mean": "reward",
}


@dataclass(slots=True)
class TwinkleAdamParams:
    """Zero-dependency ``AdamParams`` mirror compatible with Twinkle / Tinker clients."""

    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "learning_rate": float(self.learning_rate),
            "beta1": float(self.beta1),
            "beta2": float(self.beta2),
            "eps": float(self.eps),
            "weight_decay": float(self.weight_decay),
            "grad_clip_norm": float(self.grad_clip_norm),
        }


def _unwrap_result(obj: Any) -> Any:
    """Resolve a Twinkle/Tinker ``Future`` via ``.result()`` if present."""
    if obj is not None and hasattr(obj, "result") and callable(obj.result):
        return obj.result()
    return obj


def _extract_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    metrics_attr = getattr(obj, "metrics", None)
    if isinstance(metrics_attr, Mapping):
        return dict(metrics_attr)
    return {}


def normalize_twinkle_metrics(raw_metrics: Mapping[str, Any], *, drop_non_finite: bool = True) -> dict[str, float]:
    """Normalize Twinkle/Tinker step metrics into canonical WeTrain names."""
    return normalize_aliased_metrics(raw_metrics, _TWINKLE_METRIC_ALIASES, drop_non_finite=drop_non_finite)


def extract_twinkle_metrics(
    fwdbwd_result: Any,
    optim_result: Any = None,
    *,
    extra_metrics: Mapping[str, Any] | None = None,
    drop_non_finite: bool = True,
) -> dict[str, float]:
    """Extract numeric metrics from Twinkle/Tinker ``forward_backward`` & ``optim_step`` outputs."""
    merged: dict[str, Any] = {}
    merged.update(_extract_mapping(_unwrap_result(fwdbwd_result)))
    merged.update(_extract_mapping(_unwrap_result(optim_result)))
    if extra_metrics:
        merged.update(extra_metrics)
    return normalize_twinkle_metrics(merged, drop_non_finite=drop_non_finite)


class TwinkleControlAdapter(BaseRLControlAdapter):
    """Thin WeTrain control-plane adapter for ModelScope ``Twinkle`` clients."""

    METRIC_ALIASES = _TWINKLE_METRIC_ALIASES
    DEFAULT_LR = 1e-4
    FRAMEWORK_LABEL = "twinkle"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        learning_rate: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_clip_norm: float = 0.0,
        optimizer: Any = None,
        lr_getter: Callable[[], float] | None = None,
        lr_setter: Callable[[float], None] | None = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
        collapse_monitor: CollapseSpectralMonitor | None = None,
    ) -> None:
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.grad_clip_norm = float(grad_clip_norm)
        super().__init__(
            bridge,
            optimizer=optimizer,
            learning_rate=learning_rate,
            lr_getter=lr_getter,
            lr_setter=lr_setter,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            collapse_monitor=collapse_monitor,
        )

    def current_adam_params(self, *, adam_params_cls: type[Any] | None = None) -> Any:
        """Build governed ``AdamParams`` (works with ``tinker.types.AdamParams`` or fallback)."""
        lr = float(self.current_lr if self.current_lr is not None else self.DEFAULT_LR)
        if adam_params_cls is None:
            return TwinkleAdamParams(
                learning_rate=lr,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
                weight_decay=self.weight_decay,
                grad_clip_norm=self.grad_clip_norm,
            )

        candidate = {
            "learning_rate": lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
        }
        try:
            accepted = inspect.signature(adam_params_cls).parameters
            filtered = {k: v for k, v in candidate.items() if k in accepted}
            return adam_params_cls(**filtered)
        except (TypeError, ValueError):
            return adam_params_cls(learning_rate=lr)

    def evaluate_pre_commit(
        self,
        raw_metrics: Any,
        *,
        step: int,
    ) -> PreCommitDecision:
        """Evaluate ``PreCommitGate`` on a Twinkle ``ForwardBackwardOutput`` or dict before ``optim_step``."""
        metrics = extract_twinkle_metrics(raw_metrics, drop_non_finite=False)
        return super().evaluate_pre_commit(metrics, step=step)

    def report_twinkle_step(
        self,
        fwdbwd_result: Any,
        optim_result: Any = None,
        *,
        step: int,
        extra_metrics: Mapping[str, Any] | None = None,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        """Report one Twinkle step to WeTrain and sync governed LR."""
        merged = extract_twinkle_metrics(fwdbwd_result, optim_result, extra_metrics=extra_metrics)
        return self._report_rl_step(
            merged,
            step=step,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )

    def run_governed_step(
        self,
        training_client: Any,
        data: Any,
        loss_fn: Any = "cross_entropy",
        *,
        step: int,
        adam_params_cls: type[Any] | None = None,
        extra_metrics: Mapping[str, Any] | None = None,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
        save_anchor_prefix: str = "wetrain-twinkle-anchor",
    ) -> dict[str, Any]:
        """Execute one governed Twinkle step: ``forward_backward`` -> gate -> ``optim_step`` / rollback."""
        fwdbwd_res = _unwrap_result(training_client.forward_backward(data, loss_fn))
        decision = self.evaluate_pre_commit(fwdbwd_res, step=step)

        optim_res: Any = None
        rolled_back = False
        anchor_saved: str | None = None

        if decision is not None and not decision.commit:
            if (
                decision.should_rollback
                and decision.safe_anchor_path
                and hasattr(training_client, "load_state")
            ):
                _unwrap_result(training_client.load_state(decision.safe_anchor_path))
                rolled_back = True
                if self.pre_commit_gate is not None:
                    self.pre_commit_gate.reset_reject_streak()
        else:
            params = self.current_adam_params(adam_params_cls=adam_params_cls)
            optim_res = _unwrap_result(training_client.optim_step(params))
            if (
                decision is not None
                and decision.should_save_anchor
                and hasattr(training_client, "save_state")
            ):
                anchor_name = f"{save_anchor_prefix}-step-{step}"
                saved_obj = _unwrap_result(training_client.save_state(anchor_name))
                anchor_path = str(getattr(saved_obj, "path", saved_obj or anchor_name))
                if self.pre_commit_gate is not None:
                    self.pre_commit_gate.record_anchor(step=step, path=anchor_path)
                anchor_saved = anchor_path

        step_res = self.report_twinkle_step(
            fwdbwd_res,
            optim_res,
            step=step,
            extra_metrics=extra_metrics,
            rollout_texts=rollout_texts,
            tool_stall_rate=tool_stall_rate,
        )
        return {
            "step": int(step),
            "committed": True if decision is None else bool(decision.commit),
            "rolled_back": rolled_back,
            "anchor_saved": anchor_saved,
            "learning_rate": self.current_lr,
            "should_stop": self.should_stop,
            "decision": decision,
            "fwdbwd_result": fwdbwd_res,
            "optim_result": optim_res,
            "step_result": step_res,
        }


def build_twinkle_adapter(
    bridge: GenericTrainingBridge,
    *,
    learning_rate: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 0.0,
    optimizer: Any = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
) -> TwinkleControlAdapter:
    """Factory helper for :class:`TwinkleControlAdapter`."""
    return TwinkleControlAdapter(
        bridge,
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        optimizer=optimizer,
        lr_getter=lr_getter,
        lr_setter=lr_setter,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
        collapse_monitor=collapse_monitor,
    )


__all__ = [
    "TwinkleAdamParams",
    "TwinkleControlAdapter",
    "build_twinkle_adapter",
    "extract_twinkle_metrics",
    "normalize_twinkle_metrics",
]
