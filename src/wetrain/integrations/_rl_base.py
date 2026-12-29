"""Shared lightweight base adapter for external RL / post-training frameworks.

Consolidates metric alias normalization, LR binding, ``PreCommitGate`` evaluation,
``CollapseSpectralMonitor`` observation, and ``ForeignTrainerAdapter`` delegation so
individual framework adapters (``verl``, ``openrlhf``, ``torchtune``, etc.) stay
minimal, consistent, and easy to maintain.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from typing import Any

from wetrain.agents.collapse_monitor import CollapseReport, CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance._metrics import metric_float
from wetrain.governance.capabilities import LearningRateBinding
from wetrain.governance.pre_commit_gate import PreCommitDecision, PreCommitGate
from wetrain.integrations.foreign import ForeignTrainerAdapter
from wetrain.orchestration.rlvr_trust_region import AdaptiveKLLRController, TrustRegionDecision


def normalize_aliased_metrics(
    raw_metrics: Mapping[str, Any],
    aliases: Mapping[str, str],
    *,
    drop_non_finite: bool = True,
) -> dict[str, float]:
    """Extract numeric metrics plus canonical WeTrain aliases.

    When ``drop_non_finite=False`` (used by ``evaluate_pre_commit``), ``NaN`` and
    ``Inf`` values are preserved so ``PreCommitGatePolicy.reject_non_finite`` can
    actually observe and reject corrupted steps.
    """
    out: dict[str, float] = {}
    for k, v in raw_metrics.items():
        val = metric_float(v)
        if val is None or (drop_non_finite and not isfinite(val)):
            continue
        key = str(k)
        out[key] = val
        alias = aliases.get(key)
        if alias is not None and alias not in out:
            out[alias] = val
    return out


def make_callable_lr_binding(
    get_lr: Callable[[], float],
    set_lr: Callable[[float], None],
    *,
    label: str = "framework",
) -> LearningRateBinding:
    """Wrap a framework LR getter/setter pair as a validated ``LearningRateBinding``."""

    def read() -> float:
        val = float(get_lr())
        if not isfinite(val):
            raise ValueError(f"{label} learning_rate must be finite, got {val!r}")
        return val

    def write(new_lr: float) -> None:
        set_lr(float(new_lr))

    return LearningRateBinding(read=read, write=write)


class BaseRLControlAdapter:
    """Thin shared base for RL/post-training framework control-plane adapters."""

    METRIC_ALIASES: Mapping[str, str] = {}
    DEFAULT_LR: float = 1e-6
    FRAMEWORK_LABEL: str = "rl"

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any = None,
        learning_rate: float | None = None,
        lr_getter: Callable[[], float] | None = None,
        lr_setter: Callable[[float], None] | None = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
        collapse_monitor: CollapseSpectralMonitor | None = None,
        trust_region: AdaptiveKLLRController | None = None,
        use_internal_lr_fallback: bool = True,
    ) -> None:
        self.bridge = bridge
        self.apply_learning_rate = bool(apply_learning_rate)
        self.pre_commit_gate = pre_commit_gate
        self.collapse_monitor = collapse_monitor
        self.trust_region = trust_region
        self._should_stop = False
        self._last_collapse_report: CollapseReport | None = None
        self._last_trust_region_decision: TrustRegionDecision | None = None
        self._lr_value: float = float(
            learning_rate if learning_rate is not None else self.DEFAULT_LR
        )

        lr_binding: LearningRateBinding | None = None
        if lr_getter is not None and lr_setter is not None:
            lr_binding = make_callable_lr_binding(
                lr_getter, lr_setter, label=self.FRAMEWORK_LABEL
            )
            self._lr_value = float(lr_binding.read())
        elif optimizer is None and use_internal_lr_fallback:
            lr_binding = make_callable_lr_binding(
                lambda: self._lr_value,
                self._set_internal_lr,
                label=self.FRAMEWORK_LABEL,
            )

        self._optimizer = optimizer
        self._lr_binding = lr_binding
        self._adapter = ForeignTrainerAdapter(
            bridge,
            optimizer=optimizer,
            learning_rate_binding=lr_binding,
            apply_learning_rate=apply_learning_rate,
        )

    def _set_internal_lr(self, value: float) -> None:
        self._lr_value = float(value)

    @property
    def current_lr(self) -> float | None:
        if self._lr_binding is not None:
            return float(self._lr_binding.read())
        if self._optimizer is not None:
            return float(self._optimizer.param_groups[0]["lr"])
        return None

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    @property
    def last_collapse_report(self) -> CollapseReport | None:
        return self._last_collapse_report

    @property
    def last_trust_region_decision(self) -> TrustRegionDecision | None:
        return self._last_trust_region_decision

    def evaluate_trust_region(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        apply_lr: bool = True,
    ) -> TrustRegionDecision | None:
        """Evaluate attached :class:`AdaptiveKLLRController` and optionally apply governed LR."""
        if self.trust_region is None:
            return None
        metrics = normalize_aliased_metrics(raw_metrics, self.METRIC_ALIASES, drop_non_finite=False)
        kl = metrics.get("kl")
        if kl is None:
            return None
        mean_tokens = metrics.get("mean_response_tokens")
        decision = self.trust_region.step(step=step, kl=kl, mean_tokens=mean_tokens)
        self._last_trust_region_decision = decision
        if apply_lr and self.apply_learning_rate:
            if self._lr_binding is not None:
                self._lr_binding.write(decision.lr)
            elif self._optimizer is not None:
                for pg in self._optimizer.param_groups:
                    pg["lr"] = float(decision.lr)
        return decision

    def evaluate_pre_commit(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
    ) -> PreCommitDecision:
        """Evaluate ``PreCommitGate`` *before* optimizer commit."""
        if self.pre_commit_gate is None:
            return PreCommitDecision(
                commit=True,
                should_rollback=False,
                should_save_anchor=False,
                safe_anchor_path=None,
                safe_anchor_step=None,
                reason="no_gate_configured",
            )
        metrics = normalize_aliased_metrics(raw_metrics, self.METRIC_ALIASES, drop_non_finite=False)
        return self.pre_commit_gate.evaluate(step=step, metrics=metrics)

    def _report_rl_step(
        self,
        raw_metrics: Mapping[str, Any],
        *,
        step: int,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> Any:
        metrics = normalize_aliased_metrics(raw_metrics, self.METRIC_ALIASES)
        if self.collapse_monitor is not None:
            rep = self.collapse_monitor.observe(
                step=step,
                entropy=metrics.get("entropy"),
                rollout_texts=rollout_texts,
                tool_stall_rate=tool_stall_rate,
            )
            self._last_collapse_report = rep
            for k, v in rep.metrics.items():
                metrics.setdefault(f"spectral/{k}", float(v))

        outcome = self._adapter.report_step(step=step, metrics=metrics)
        if getattr(outcome, "should_stop", False):
            self._should_stop = True
        return outcome

    def finish(self) -> None:
        self._adapter.finish()


__all__ = [
    "BaseRLControlAdapter",
    "make_callable_lr_binding",
    "normalize_aliased_metrics",
]
