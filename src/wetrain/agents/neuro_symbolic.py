"""Async Neuro-Symbolic Advisor: non-blocking neural diagnosis + deterministic governance.

Architecture:
- **Slow async neural channel**: inspects recent training telemetry plus optional
  ``CausalPriorRecommendation`` in a background worker thread (e.g., calling an LLM
  or heuristic diagnostic model) without ever blocking the inner training step loop.
- **Fast deterministic symbolic gate**: every proposal emitted by the slow channel
  must pass strict symbolic verification (allowed action whitelist, confidence floor,
  finite bounds ``[min_lr, max_lr]``, causal safe-LR ceiling, and per-step relative
  change cap) before the inner loop can consume it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from wetrain.memory.causal_prior import CausalPriorRecommendation

AdvisorAction = Literal["hold", "adjust_learning_rate", "trigger_shadow_fork"]
ALLOWED_ADVISOR_ACTIONS: frozenset[str] = frozenset(
    {"hold", "adjust_learning_rate", "trigger_shadow_fork"}
)


@dataclass(slots=True)
class AdvisorProposal:
    """Raw proposal emitted by a neural/LLM or heuristic diagnostic backend."""

    step: int
    action: AdvisorAction
    confidence: float
    diagnosis: str
    target_lr: float | None = None
    suggested_shadow_lrs: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VerifiedProposal:
    """Symbolically audited proposal ready (or rejected) for inner-loop consumption."""

    proposal: AdvisorProposal
    verified: bool
    rejection_reasons: list[str] = field(default_factory=list)
    clamped_lr: float | None = None


@dataclass(slots=True)
class SymbolicGatePolicy:
    """Deterministic guardrails enforced on every async neural proposal."""

    min_confidence: float = 0.65
    min_lr: float = 1e-6
    max_lr: float = 5e-4
    max_relative_lr_ratio: float = 2.5
    respect_causal_ceiling: bool = True
    clamp_to_safe_bounds: bool = False


DiagnosisFn = Callable[
    [int, Sequence[Mapping[str, float]], float, CausalPriorRecommendation | None],
    AdvisorProposal,
]


def default_heuristic_diagnosis(
    step: int,
    recent_metrics: Sequence[Mapping[str, float]],
    current_lr: float,
    causal_prior: CausalPriorRecommendation | None,
) -> AdvisorProposal:
    """Zero-dependency fallback advisor for offline testing and deterministic baselines."""
    if not recent_metrics:
        return AdvisorProposal(
            step=step,
            action="hold",
            confidence=0.9,
            diagnosis="No telemetry available yet; holding current configuration.",
        )

    latest = recent_metrics[-1]
    kl = latest.get("kl_penalty", latest.get("dpo/kl_penalty", 0.0))
    if causal_prior is not None and causal_prior.safe_lr_ceiling is not None:
        if current_lr > causal_prior.safe_lr_ceiling:
            target = causal_prior.recommended_lr or causal_prior.safe_lr_ceiling
            return AdvisorProposal(
                step=step,
                action="adjust_learning_rate",
                confidence=0.92,
                diagnosis=(
                    f"Current lr={current_lr:.2e} exceeds causal safe ceiling "
                    f"{causal_prior.safe_lr_ceiling:.2e}; recommend reducing to {target:.2e}."
                ),
                target_lr=target,
            )

    if kl > 0.12:
        return AdvisorProposal(
            step=step,
            action="adjust_learning_rate",
            confidence=0.85,
            diagnosis=f"Elevated KL ({kl:.4f} > 0.12); proactively halve learning rate.",
            target_lr=current_lr * 0.5,
        )

    if len(recent_metrics) >= 3:
        losses = [m.get("loss", m.get("dpo/ln_dpo_loss")) for m in recent_metrics[-3:]]
        if all(isinstance(v, (int, float)) for v in losses):
            l0, l1, l2 = float(losses[0] or 0.0), float(losses[1] or 0.0), float(losses[2] or 0.0)
            if abs(l2 - l0) < 1e-3 and abs(l1 - l0) < 1e-3:
                return AdvisorProposal(
                    step=step,
                    action="trigger_shadow_fork",
                    confidence=0.80,
                    diagnosis="Detected 3-step loss plateau; recommend counterfactual shadow fork.",
                    suggested_shadow_lrs=[current_lr * 0.5, current_lr, current_lr * 1.5],
                )

    return AdvisorProposal(
        step=step,
        action="hold",
        confidence=0.90,
        diagnosis="Training trajectory healthy; maintain current learning rate.",
    )


class AsyncNeuroSymbolicAdvisor:
    """Non-blocking background advisor gated by deterministic symbolic verification."""

    def __init__(
        self,
        *,
        diagnosis_fn: DiagnosisFn | None = None,
        policy: SymbolicGatePolicy | None = None,
        window_size: int = 8,
    ) -> None:
        self._diagnosis_fn: DiagnosisFn = diagnosis_fn or default_heuristic_diagnosis
        self.policy = policy or SymbolicGatePolicy()
        self.window_size = max(1, int(window_size))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wetrain-advisor")
        self._lock = threading.Lock()
        self._closed = False
        self._history: list[dict[str, float]] = []
        self._inflight: Future[VerifiedProposal] | None = None
        self._latest_verified: VerifiedProposal | None = None
        self._audit_log: list[VerifiedProposal] = []

    def __enter__(self) -> AsyncNeuroSymbolicAdvisor:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _effective_upper_lr(self, causal_prior: CausalPriorRecommendation | None) -> float:
        upper = self.policy.max_lr
        if (
            self.policy.respect_causal_ceiling
            and causal_prior is not None
            and causal_prior.safe_lr_ceiling is not None
        ):
            upper = min(upper, causal_prior.safe_lr_ceiling)
        return upper

    def _verify(
        self,
        proposal: AdvisorProposal,
        *,
        current_lr: float,
        causal_prior: CausalPriorRecommendation | None,
    ) -> VerifiedProposal:
        reasons: list[str] = []

        if proposal.action not in ALLOWED_ADVISOR_ACTIONS:
            reasons.append(f"disallowed_action:{proposal.action}")

        if not isfinite(proposal.confidence) or proposal.confidence < self.policy.min_confidence:
            reasons.append(
                f"low_confidence:{proposal.confidence:.2f}<{self.policy.min_confidence:.2f}"
            )

        upper = self._effective_upper_lr(causal_prior)
        clamped_lr: float | None = None
        if proposal.action == "adjust_learning_rate":
            if proposal.target_lr is None or not isfinite(proposal.target_lr) or proposal.target_lr <= 0.0:
                reasons.append("invalid_target_lr")
            else:
                target = float(proposal.target_lr)
                if self.policy.clamp_to_safe_bounds and not reasons:
                    # Directional clamping: never deadlock moves toward the safe envelope.
                    candidate = target
                    if current_lr > 0.0:
                        candidate = max(
                            current_lr / self.policy.max_relative_lr_ratio,
                            min(current_lr * self.policy.max_relative_lr_ratio, candidate),
                        )
                    if current_lr > upper and target < current_lr:
                        clamped_lr = max(upper, min(candidate, current_lr))
                    elif current_lr < self.policy.min_lr and target > current_lr:
                        clamped_lr = min(self.policy.min_lr, max(candidate, current_lr))
                    else:
                        clamped_lr = max(self.policy.min_lr, min(upper, candidate))
                    if clamped_lr != target:
                        reasons_note = f"clamped:{target:.2e}->{clamped_lr:.2e}"
                        return VerifiedProposal(
                            proposal=proposal,
                            verified=True,
                            rejection_reasons=[reasons_note],
                            clamped_lr=clamped_lr,
                        )
                else:
                    if target < self.policy.min_lr or target > upper:
                        reasons.append(
                            f"lr_out_of_bounds:{target:.2e} not in [{self.policy.min_lr:.2e}, {upper:.2e}]"
                        )
                    if current_lr > 0.0:
                        ratio = max(target / current_lr, current_lr / target)
                        if ratio > self.policy.max_relative_lr_ratio:
                            reasons.append(
                                f"lr_jump_too_large:ratio={ratio:.2f}>{self.policy.max_relative_lr_ratio:.2f}"
                            )
                    if not reasons:
                        clamped_lr = target
        elif proposal.action == "trigger_shadow_fork":
            if not proposal.suggested_shadow_lrs:
                reasons.append("empty_shadow_lrs")
            else:
                for raw_lr in proposal.suggested_shadow_lrs:
                    if not isinstance(raw_lr, (int, float)) or isinstance(raw_lr, bool) or not isfinite(float(raw_lr)):
                        reasons.append("invalid_shadow_lr")
                        break
                    val = float(raw_lr)
                    if val < self.policy.min_lr or val > upper:
                        reasons.append(
                            f"shadow_lr_out_of_bounds:{val:.2e} not in [{self.policy.min_lr:.2e}, {upper:.2e}]"
                        )
                        break

        return VerifiedProposal(
            proposal=proposal,
            verified=len(reasons) == 0,
            rejection_reasons=reasons,
            clamped_lr=clamped_lr,
        )

    def submit_telemetry(
        self,
        *,
        step: int,
        metrics: Mapping[str, Any],
        current_lr: float,
        causal_prior: CausalPriorRecommendation | None = None,
    ) -> bool:
        """Record step metrics and dispatch async diagnosis if worker is idle.

        Returns ``True`` if a new background diagnosis task was scheduled,
        ``False`` if a previous diagnosis is still running (never blocks).
        """
        clean_metrics = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(float(v))
        }
        with self._lock:
            if self._closed:
                return False
            self._history.append(clean_metrics)
            if len(self._history) > self.window_size:
                self._history = self._history[-self.window_size :]

            if self._inflight is not None and not self._inflight.done():
                return False

            if self._inflight is not None and self._inflight.done():
                self._collect_done_locked()

            snapshot = list(self._history)
            self._inflight = self._executor.submit(
                self._run_worker,
                step,
                snapshot,
                float(current_lr),
                causal_prior,
            )
            return True

    def _run_worker(
        self,
        step: int,
        snapshot: Sequence[Mapping[str, float]],
        current_lr: float,
        causal_prior: CausalPriorRecommendation | None,
    ) -> VerifiedProposal:
        try:
            proposal = self._diagnosis_fn(step, snapshot, current_lr, causal_prior)
        except Exception as exc:
            fallback = AdvisorProposal(
                step=step,
                action="hold",
                confidence=0.0,
                diagnosis=f"Diagnosis backend raised {type(exc).__name__}: {exc}",
            )
            return VerifiedProposal(
                proposal=fallback,
                verified=False,
                rejection_reasons=[f"backend_exception:{type(exc).__name__}"],
            )
        return self._verify(proposal, current_lr=current_lr, causal_prior=causal_prior)

    def _collect_done_locked(self) -> None:
        if self._inflight is not None and self._inflight.done():
            result = self._inflight.result()
            self._audit_log.append(result)
            if result.verified:
                self._latest_verified = result
            self._inflight = None

    def poll_verified(self, *, wait: bool = False, timeout: float | None = None) -> VerifiedProposal | None:
        """Non-blocking poll (or optional wait) to consume the latest verified proposal."""
        fut: Future[VerifiedProposal] | None = None
        with self._lock:
            fut = self._inflight
        if wait and fut is not None:
            fut.result(timeout=timeout)
        with self._lock:
            self._collect_done_locked()
            out = self._latest_verified
            self._latest_verified = None
            return out

    @property
    def audit_log(self) -> list[VerifiedProposal]:
        with self._lock:
            self._collect_done_locked()
            return list(self._audit_log)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True)
