"""Entropy & Collapse Spectral Early-Warning Monitor for RLVR / Agentic RL.

Detects policy collapse *before* KL explodes or reward drops to zero, using three
zero-model-inference spectral signals:

1. **Entropy collapse velocity & acceleration**: tracks rolling policy entropy
   drop rate (first derivative) and collapse acceleration (second derivative).
2. **CoT repetition / mode collapse via zlib compression ratio & n-gram diversity**:
   highly repetitive "thinking loops" compress to very low ratios (< 0.28) and
   exhibit low distinct-4-gram ratios, detectable in < 1 ms on CPU.
3. **Agentic tool-loop stall rate**: for multi-turn ReTool / coding RL, tracks
   the fraction of rollouts stuck repeating failed tool calls without progress.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

Severity = Literal["healthy", "warning", "critical"]
RecommendedAction = Literal["hold", "boost_exploration", "trigger_shadow_fork", "reduce_lr"]


@dataclass(slots=True)
class CollapseMonitorConfig:
    """Thresholds for early-warning spectral collapse detection."""

    min_entropy: float = 0.15
    max_entropy_drop_per_step: float = 0.20
    min_compression_ratio: float = 0.28
    min_distinct_4gram_ratio: float = 0.35
    max_tool_stall_rate: float = 0.40
    min_text_chars_for_compression: int = 80
    history_window: int = 10


@dataclass(slots=True)
class CollapseReport:
    """Structured early-warning diagnosis for one RL/post-training step."""

    step: int
    severity: Severity
    recommended_action: RecommendedAction
    signals: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def compute_compression_ratio(text: str) -> float:
    """Return ``len(zlib.compress(utf8)) / len(utf8)``; lower means more repetitive."""
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return 1.0
    compressed = zlib.compress(raw, level=6)
    return len(compressed) / len(raw)


def compute_distinct_ngram_ratio(text: str, n: int = 4) -> float:
    """Return fraction of unique whitespace n-grams in ``text``."""
    tokens = text.split()
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


class CollapseSpectralMonitor:
    """Stateful zero-GPU early-warning monitor for entropy & reasoning collapse."""

    def __init__(self, config: CollapseMonitorConfig | None = None) -> None:
        self.config = config or CollapseMonitorConfig()
        self._entropy_history: list[float] = []

    def observe(
        self,
        *,
        step: int,
        entropy: float | None = None,
        rollout_texts: Sequence[str] | None = None,
        tool_stall_rate: float | None = None,
    ) -> CollapseReport:
        """Evaluate step telemetry and emit early-warning severity + recommended action."""
        signals: list[str] = []
        diag_metrics: dict[str, float] = {}

        # 1. Policy entropy floor, velocity, and acceleration.
        if entropy is not None and isfinite(float(entropy)):
            ent = float(entropy)
            self._entropy_history.append(ent)
            if len(self._entropy_history) > self.config.history_window:
                self._entropy_history = self._entropy_history[-self.config.history_window :]
            diag_metrics["entropy"] = ent

            if ent < self.config.min_entropy:
                signals.append(f"entropy_floor_breach:{ent:.4f}<{self.config.min_entropy:.4f}")

            if len(self._entropy_history) >= 2:
                velocity = self._entropy_history[-1] - self._entropy_history[-2]
                diag_metrics["entropy_velocity"] = velocity
                if -velocity > self.config.max_entropy_drop_per_step:
                    signals.append(
                        f"rapid_entropy_drop:{-velocity:.4f}>{self.config.max_entropy_drop_per_step:.4f}"
                    )
            if len(self._entropy_history) >= 3:
                v_prev = self._entropy_history[-2] - self._entropy_history[-3]
                v_curr = self._entropy_history[-1] - self._entropy_history[-2]
                accel = v_curr - v_prev
                diag_metrics["entropy_acceleration"] = accel
                if v_curr < 0.0 and accel < -self.config.max_entropy_drop_per_step * 0.5:
                    signals.append(f"accelerating_entropy_collapse:accel={accel:.4f}")

        # 2. Textual CoT repetition via zlib compression & distinct-4-gram ratio.
        if rollout_texts:
            long_texts = [
                t for t in rollout_texts if len(t) >= self.config.min_text_chars_for_compression
            ]
            if long_texts:
                comp_ratios = [compute_compression_ratio(t) for t in long_texts]
                ngram_ratios = [compute_distinct_ngram_ratio(t, n=4) for t in long_texts]
                mean_comp = sum(comp_ratios) / len(comp_ratios)
                mean_ngram = sum(ngram_ratios) / len(ngram_ratios)
                diag_metrics["mean_compression_ratio"] = mean_comp
                diag_metrics["mean_distinct_4gram"] = mean_ngram

                if mean_comp < self.config.min_compression_ratio:
                    signals.append(
                        f"cot_repetition_compression:{mean_comp:.3f}<{self.config.min_compression_ratio:.3f}"
                    )
                if mean_ngram < self.config.min_distinct_4gram_ratio:
                    signals.append(
                        f"cot_low_ngram_diversity:{mean_ngram:.3f}<{self.config.min_distinct_4gram_ratio:.3f}"
                    )

        # 3. Agentic multi-turn tool-stall rate.
        if tool_stall_rate is not None and isfinite(float(tool_stall_rate)):
            stall = float(tool_stall_rate)
            diag_metrics["tool_stall_rate"] = stall
            if stall > self.config.max_tool_stall_rate:
                signals.append(
                    f"agentic_tool_stall:{stall:.3f}>{self.config.max_tool_stall_rate:.3f}"
                )

        # Synthesize severity and recommended control-plane action.
        if not signals:
            severity: Severity = "healthy"
            action: RecommendedAction = "hold"
        elif len(signals) >= 2 or any("entropy_floor_breach" in s for s in signals):
            severity = "critical"
            action = "trigger_shadow_fork" if any("entropy" in s for s in signals) else "reduce_lr"
        else:
            severity = "warning"
            action = "boost_exploration"

        return CollapseReport(
            step=step,
            severity=severity,
            recommended_action=action,
            signals=signals,
            metrics=diag_metrics,
        )


__all__ = [
    "CollapseMonitorConfig",
    "CollapseReport",
    "CollapseSpectralMonitor",
    "compute_compression_ratio",
    "compute_distinct_ngram_ratio",
]
