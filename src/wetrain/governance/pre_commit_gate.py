"""Pre-Commit Gate & Ping-Pong Safe Anchor for zero-pollution training protection.

Evaluates step metrics *after* ``forward_backward`` and *before* ``optim_step``.
When an acute instability signal fires (KL spike, gradient explosion, non-finite
loss, or sudden loss jump), the gate rejects the commit so the bad update is
never applied to model weights, and can trigger rollback to the most recent
verified healthy Ping-Pong anchor.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from wetrain.governance._metrics import scalar_metrics


@dataclass(slots=True)
class PreCommitGatePolicy:
    """Deterministic safety thresholds checked before committing an optimizer step."""

    max_kl: float | None = None
    kl_metric: str = "dpo/kl_penalty"
    max_grad_norm: float | None = None
    grad_norm_metric: str = "grad_norm"
    max_loss_ratio: float | None = None
    loss_metric: str = "loss"
    reject_non_finite: bool = True
    rollback_after_consecutive_rejects: int = 1
    anchor_interval_steps: int = 2
    loss_ema_alpha: float = 0.2

    def __post_init__(self) -> None:
        if self.max_kl is not None and self.max_kl <= 0.0:
            raise ValueError("PreCommitGatePolicy.max_kl must be > 0 or None")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0.0:
            raise ValueError("PreCommitGatePolicy.max_grad_norm must be > 0 or None")
        if self.max_loss_ratio is not None and self.max_loss_ratio <= 1.0:
            raise ValueError("PreCommitGatePolicy.max_loss_ratio must be > 1.0 or None")
        if self.rollback_after_consecutive_rejects <= 0:
            raise ValueError("rollback_after_consecutive_rejects must be > 0")
        if self.anchor_interval_steps <= 0:
            raise ValueError("anchor_interval_steps must be > 0")

    @classmethod
    def for_rlvr(
        cls,
        *,
        kl_metric: str = "kl",
        max_kl: float | None = None,
        max_grad_norm: float | None = None,
        rollback_after_consecutive_rejects: int = 1,
        anchor_interval_steps: int = 2,
    ) -> "PreCommitGatePolicy":
        """Preset policy calibrated for GRPO / RLVR loops (e.g. veRL, TRL).

        Disables ``max_loss_ratio`` (on-policy GRPO ``pg_loss`` oscillates near
        zero and triggers false positives under ratio checks), binds ``kl_metric``
        to the canonical RL adapter alias ``"kl"``, and leaves ``max_kl`` off by
        default to avoid cumulative-KL hard-veto deadlocks. Pair with
        :class:`~wetrain.orchestration.AdaptiveKLLRController` for smooth drift
        control and anchor rollback.
        """
        return cls(
            max_kl=max_kl,
            kl_metric=kl_metric,
            max_grad_norm=max_grad_norm,
            max_loss_ratio=None,
            reject_non_finite=True,
            rollback_after_consecutive_rejects=rollback_after_consecutive_rejects,
            anchor_interval_steps=anchor_interval_steps,
        )


@dataclass(slots=True)
class PreCommitDecision:
    """Result of evaluating one step before ``optim_step``."""

    commit: bool
    should_rollback: bool
    should_save_anchor: bool
    safe_anchor_path: str | None
    safe_anchor_step: int | None
    reason: str
    triggers: list[str] = field(default_factory=list)


class PreCommitGate:
    """Stateful pre-commit safety gate with dual-slot Ping-Pong safe anchors."""

    def __init__(self, policy: PreCommitGatePolicy | None = None) -> None:
        self.policy = policy or PreCommitGatePolicy()
        self._healthy_loss_ema: float | None = None
        self._healthy_streak: int = 0
        self._consecutive_rejects: int = 0
        self._committed_steps: int = 0
        self._rejected_steps: int = 0
        self._rollbacks_triggered: int = 0
        self._anchors_saved: int = 0
        # Ping-Pong dual anchor slots: (step, path).
        self._slots: list[tuple[int, str] | None] = [None, None]
        self._active_slot: int = -1

    @property
    def active_anchor(self) -> tuple[int, str] | None:
        if self._active_slot < 0:
            return None
        return self._slots[self._active_slot]

    @property
    def previous_anchor(self) -> tuple[int, str] | None:
        if self._active_slot < 0:
            return None
        return self._slots[1 - self._active_slot]

    def record_anchor(self, *, step: int, path: str) -> str:
        """Rotate Ping-Pong slots and record a newly verified pre-update safe anchor."""
        cleaned = str(path).strip()
        if not cleaned:
            raise ValueError("PreCommitGate.record_anchor requires a non-empty path")
        next_slot = 0 if self._active_slot != 0 else 1
        self._slots[next_slot] = (int(step), cleaned)
        self._active_slot = next_slot
        self._anchors_saved += 1
        return f"slot_{next_slot}"

    def promote_previous_anchor(self) -> tuple[int, str] | None:
        """Fall back to the alternate Ping-Pong slot if the active anchor is unusable."""
        if self._active_slot < 0:
            return None
        alt_slot = 1 - self._active_slot
        if self._slots[alt_slot] is None:
            return None
        self._active_slot = alt_slot
        return self._slots[alt_slot]

    def reset_reject_streak(self) -> None:
        """Clear consecutive-reject counter after a rollback completes."""
        self._consecutive_rejects = 0

    def evaluate(self, *, step: int, metrics: Mapping[str, Any]) -> PreCommitDecision:
        """Decide whether to commit ``optim_step``, skip it, or roll back to a safe anchor."""
        del step
        triggers: list[str] = []
        values = scalar_metrics(metrics)
        # Legacy thresholds accept numeric strings and other float-convertible
        # Python values. Check these for NaN and infinity before comparing limits.
        for key, limit in (
            (self.policy.kl_metric, self.policy.max_kl),
            (self.policy.grad_norm_metric, self.policy.max_grad_norm),
        ):
            if limit is None or key in values or key not in metrics:
                continue
            raw = metrics[key]
            if not isinstance(raw, bool) and not hasattr(raw, "ndim"):
                values[key] = float(raw)

        if self.policy.reject_non_finite:
            for key, value in values.items():
                if not isfinite(value):
                    triggers.append(f"non_finite:{key}")

        if self.policy.max_kl is not None and self.policy.kl_metric in values:
            kl_val = values[self.policy.kl_metric]
            if isfinite(kl_val) and kl_val > self.policy.max_kl:
                triggers.append(f"kl_exceeded:{kl_val:.4f}>{self.policy.max_kl:.4f}")

        if self.policy.max_grad_norm is not None and self.policy.grad_norm_metric in values:
            gn_val = values[self.policy.grad_norm_metric]
            if isfinite(gn_val) and gn_val > self.policy.max_grad_norm:
                triggers.append(f"grad_norm_exceeded:{gn_val:.4f}>{self.policy.max_grad_norm:.4f}")

        loss_val = values.get(self.policy.loss_metric)
        if loss_val is not None and not isfinite(loss_val):
            loss_val = None
        if (
            loss_val is not None
            and self.policy.max_loss_ratio is not None
            and self._healthy_loss_ema is not None
            and self._healthy_loss_ema > 1e-8
            and loss_val > self._healthy_loss_ema * self.policy.max_loss_ratio
        ):
            triggers.append(f"loss_spike:{loss_val:.4f}>{self._healthy_loss_ema * self.policy.max_loss_ratio:.4f}")

        anchor = self.active_anchor
        anchor_step = anchor[0] if anchor is not None else None
        anchor_path = anchor[1] if anchor is not None else None

        if triggers:
            self._rejected_steps += 1
            self._consecutive_rejects += 1
            self._healthy_streak = 0
            should_rollback = (
                anchor_path is not None
                and self._consecutive_rejects >= self.policy.rollback_after_consecutive_rejects
            )
            if should_rollback:
                self._rollbacks_triggered += 1
            return PreCommitDecision(
                commit=False,
                should_rollback=should_rollback,
                should_save_anchor=False,
                safe_anchor_path=anchor_path,
                safe_anchor_step=anchor_step,
                reason="; ".join(triggers),
                triggers=triggers,
            )

        # Healthy step: allow commit, update EMA, and signal anchor save on schedule.
        self._committed_steps += 1
        self._consecutive_rejects = 0
        self._healthy_streak += 1
        if loss_val is not None:
            if self._healthy_loss_ema is None:
                self._healthy_loss_ema = loss_val
            else:
                alpha = self.policy.loss_ema_alpha
                self._healthy_loss_ema = alpha * loss_val + (1.0 - alpha) * self._healthy_loss_ema

        should_save = (
            self._active_slot < 0
            or (self._healthy_streak % self.policy.anchor_interval_steps == 0)
        )
        return PreCommitDecision(
            commit=True,
            should_rollback=False,
            should_save_anchor=should_save,
            safe_anchor_path=anchor_path,
            safe_anchor_step=anchor_step,
            reason="healthy",
            triggers=[],
        )

    def stats(self) -> dict[str, Any]:
        anchor = self.active_anchor
        return {
            "committed_steps": self._committed_steps,
            "rejected_steps": self._rejected_steps,
            "rollbacks_triggered": self._rollbacks_triggered,
            "anchors_saved": self._anchors_saved,
            "active_anchor_step": anchor[0] if anchor is not None else None,
            "active_anchor_path": anchor[1] if anchor is not None else None,
            "healthy_loss_ema": self._healthy_loss_ema,
        }


__all__ = [
    "PreCommitDecision",
    "PreCommitGate",
    "PreCommitGatePolicy",
]
