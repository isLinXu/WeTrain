"""Scale-invariant adaptive KL/LR trust-region controller for RLVR loops.

Motivated by controlled ``veRL 0.8.0`` experiments on ``Qwen2.5-0.5B`` and ``1.5B``:
1. Naive skip-only ``max_kl`` vetoes cause cumulative-KL deadlock because skipping
   an optimizer step does not pull ``pi_theta`` back toward ``pi_ref``.
2. Absolute KL thresholds are not scale-invariant (``1.5B`` ran at 7–10× smaller
   KL than ``0.5B``).
3. Stronger models can suffer silent CoT-length collapse even at modest KL.

This controller tracks online early-step baselines for both KL divergence and mean
response length, and proposes trust-region actions: ``commit``,
``damp`` (raise ``kl_coef``, lower ``lr``), ``relax``, or ``rollback`` (restore
healthy safe anchor and clear optimizer momentum).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TrustRegionConfig:
    """Configuration for :class:`AdaptiveKLLRController`."""

    base_lr: float
    base_kl_coef: float = 0.01
    min_lr_scale: float = 0.25
    max_kl_coef: float = 0.20
    # Calibration window over early finite observations.
    warmup_steps: int = 3
    # Relative KL multipliers against calibrated early-step baseline KL.
    soft_kl_multiplier: float = 2.0
    hard_kl_multiplier: float = 3.5
    relax_kl_multiplier: float = 1.2
    # Optional floor so tiny warmup KL doesn't trigger noise spikes.
    min_soft_kl: float = 0.012
    min_hard_kl: float = 0.025
    # CoT length collapse guard (fraction of calibrated early mean tokens).
    enable_length_guard: bool = True
    min_length_ratio: float = 0.78
    # Damping / relaxation factors.
    damp_lr_factor: float = 0.85
    damp_kl_factor: float = 1.4
    relax_lr_factor: float = 1.05
    relax_kl_factor: float = 1.15
    rollback_lr_factor: float = 0.65
    rollback_kl_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be > 0")
        if self.base_kl_coef <= 0.0:
            raise ValueError("base_kl_coef must be > 0")
        if self.warmup_steps <= 0:
            raise ValueError("warmup_steps must be > 0")
        if not (0.0 < self.min_lr_scale <= 1.0):
            raise ValueError("min_lr_scale must be in (0, 1]")
        if self.max_kl_coef < self.base_kl_coef:
            raise ValueError("max_kl_coef must be >= base_kl_coef")
        if self.hard_kl_multiplier <= self.soft_kl_multiplier:
            raise ValueError("hard_kl_multiplier must be > soft_kl_multiplier")


@dataclass(slots=True)
class TrustRegionDecision:
    """Per-step control decision emitted by :class:`AdaptiveKLLRController`."""

    action: str  # "warmup" | "commit" | "damp" | "relax" | "rollback"
    lr: float
    kl_coef: float
    should_rollback: bool
    should_save_anchor: bool
    reason: str
    triggers: list[str] = field(default_factory=list)


class AdaptiveKLLRController:
    """Scale-calibrated KL/LR & CoT-length controller for RLVR."""

    def __init__(self, config: TrustRegionConfig) -> None:
        self.config = config
        self.current_lr = config.base_lr
        self.current_kl_coef = config.base_kl_coef
        self._kl_samples: list[float] = []
        self._len_samples: list[float] = []
        self._baseline_kl: float | None = None
        self._baseline_len: float | None = None
        self._n_damp = 0
        self._n_rollback = 0

    @property
    def calibrated(self) -> bool:
        return self._baseline_kl is not None

    @property
    def soft_kl_threshold(self) -> float | None:
        if self._baseline_kl is None:
            return None
        return max(self.config.min_soft_kl, self._baseline_kl * self.config.soft_kl_multiplier)

    @property
    def hard_kl_threshold(self) -> float | None:
        if self._baseline_kl is None:
            return None
        return max(self.config.min_hard_kl, self._baseline_kl * self.config.hard_kl_multiplier)

    @property
    def min_tokens_threshold(self) -> float | None:
        if self._baseline_len is None or not self.config.enable_length_guard:
            return None
        return self._baseline_len * self.config.min_length_ratio

    def step(
        self,
        *,
        step: int,
        kl: float,
        mean_tokens: float | None = None,
    ) -> TrustRegionDecision:
        """Observe post-backward step telemetry and return a trust-region decision."""
        cfg = self.config
        if not math.isfinite(kl):
            # Non-finite values are handled by PreCommitGate(reject_non_finite=True).
            return TrustRegionDecision(
                action="damp",
                lr=self.current_lr,
                kl_coef=self.current_kl_coef,
                should_rollback=False,
                should_save_anchor=False,
                reason="non_finite_kl",
                triggers=["non_finite_kl"],
            )

        # Calibrate baseline from first `warmup_steps` positive KL observations.
        if not self.calibrated:
            if kl > 0.0:
                self._kl_samples.append(kl)
            if mean_tokens is not None and math.isfinite(mean_tokens) and mean_tokens > 0.0:
                self._len_samples.append(mean_tokens)
            if len(self._kl_samples) >= cfg.warmup_steps:
                self._baseline_kl = sum(self._kl_samples) / len(self._kl_samples)
                if self._len_samples:
                    self._baseline_len = sum(self._len_samples) / len(self._len_samples)
            return TrustRegionDecision(
                action="warmup",
                lr=self.current_lr,
                kl_coef=self.current_kl_coef,
                should_rollback=False,
                should_save_anchor=(step <= 2 or step % 2 == 0),
                reason="calibrating_baseline",
            )

        soft_kl = self.soft_kl_threshold
        hard_kl = self.hard_kl_threshold
        min_tok = self.min_tokens_threshold
        assert soft_kl is not None and hard_kl is not None

        triggers: list[str] = []
        len_collapsed = (
            min_tok is not None
            and mean_tokens is not None
            and math.isfinite(mean_tokens)
            and mean_tokens < min_tok
        )
        if len_collapsed:
            triggers.append(f"cot_length_collapse:{mean_tokens:.1f}<{min_tok:.1f}")

        min_lr = cfg.base_lr * cfg.min_lr_scale

        # Emergency rollback path: restores anchor + clears momentum + damps.
        if kl > hard_kl:
            triggers.insert(0, f"kl_hard:{kl:.4f}>{hard_kl:.4f}")
            self.current_kl_coef = min(self.current_kl_coef * cfg.rollback_kl_factor, cfg.max_kl_coef)
            self.current_lr = max(self.current_lr * cfg.rollback_lr_factor, min_lr)
            self._n_rollback += 1
            return TrustRegionDecision(
                action="rollback",
                lr=self.current_lr,
                kl_coef=self.current_kl_coef,
                should_rollback=True,
                should_save_anchor=False,
                reason=triggers[0],
                triggers=triggers,
            )

        # Soft trust-region damping path: handles KL drift and/or CoT collapse.
        if kl > soft_kl or len_collapsed:
            if kl > soft_kl:
                triggers.insert(0, f"kl_soft:{kl:.4f}>{soft_kl:.4f}")
            self.current_kl_coef = min(self.current_kl_coef * cfg.damp_kl_factor, cfg.max_kl_coef)
            self.current_lr = max(self.current_lr * cfg.damp_lr_factor, min_lr)
            self._n_damp += 1
            return TrustRegionDecision(
                action="damp",
                lr=self.current_lr,
                kl_coef=self.current_kl_coef,
                should_rollback=False,
                should_save_anchor=False,
                reason=triggers[0],
                triggers=triggers,
            )

        # Relaxation path when safely inside trust region.
        relax_kl = max(cfg.min_soft_kl * 0.5, (self._baseline_kl or 0.0) * cfg.relax_kl_multiplier)
        if kl < relax_kl and not len_collapsed and (
            self.current_kl_coef > cfg.base_kl_coef or self.current_lr < cfg.base_lr
        ):
            self.current_kl_coef = max(self.current_kl_coef / cfg.relax_kl_factor, cfg.base_kl_coef)
            self.current_lr = min(self.current_lr * cfg.relax_lr_factor, cfg.base_lr)
            return TrustRegionDecision(
                action="relax",
                lr=self.current_lr,
                kl_coef=self.current_kl_coef,
                should_rollback=False,
                should_save_anchor=(step % 2 == 0),
                reason="inside_trust_region",
            )

        return TrustRegionDecision(
            action="commit",
            lr=self.current_lr,
            kl_coef=self.current_kl_coef,
            should_rollback=False,
            should_save_anchor=(step % 2 == 0),
            reason="ok",
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_lr": self.current_lr,
            "current_kl_coef": self.current_kl_coef,
            "baseline_kl": self._baseline_kl,
            "baseline_len": self._baseline_len,
            "n_damp": self._n_damp,
            "n_rollback": self._n_rollback,
        }


__all__ = [
    "AdaptiveKLLRController",
    "TrustRegionConfig",
    "TrustRegionDecision",
]
