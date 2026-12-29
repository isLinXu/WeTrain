"""Statistical prediction agents for proactive training adaptation."""

from __future__ import annotations

import math
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from .base import AgentDecision, BaseAgent


class ExponentialSmoothingLRAgent(BaseAgent):
    """Proactively adjust learning rate using exponential smoothing trend prediction.

    Rather than waiting for a plateau (like ``AdaptiveLRAgent``), this agent
    predicts the metric's future value using single exponential smoothing and
    acts *before* the trend fully flattens. It maintains a smoothed value and
    a smoothed trend component, then extrapolates one step ahead. When the
    predicted value indicates degradation for ``patience`` consecutive steps,
    the learning rate is reduced.

    Parameters
    ----------
    alpha:
        Smoothing factor for the level component (0 < alpha < 1).
        Higher values make the agent more responsive to recent changes.
    beta:
        Smoothing factor for the trend component (0 < beta < 1).
        Higher values make the trend estimate more responsive.
    patience:
        Number of consecutive predicted-degradation steps before acting.
    reduce_factor:
        Multiplier applied to the current learning rate when acting.
    min_lr:
        Floor below which the learning rate will not be reduced.
    metric:
        Name of the metric to monitor (e.g. ``"loss"``).
    direction:
        ``"min"`` if lower is better, ``"max"`` if higher is better.
    min_confidence:
        Minimum prediction confidence in ``[0, 1]`` required to act. Confidence
        is derived from the volatility of the smoothed trend: when the trend
        estimate itself is unstable the forecast is unreliable, so the agent
        defers and lets reactive agents (e.g. ``PlateauLRDecayAgent``) act on
        confirmed plateaus instead. The default of ``0.0`` never gates on
        confidence, preserving the purely predictive behavior.
    confidence_window:
        Number of recent trend estimates used to gauge trend volatility.
    """

    name = "exponential-smoothing-lr-agent"

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.1,
        patience: int = 2,
        reduce_factor: float = 0.5,
        min_lr: float = 1e-5,
        *,
        metric: str = "loss",
        direction: str = "min",
        min_confidence: float = 0.0,
        confidence_window: int = 5,
    ) -> None:
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if not (0 < beta < 1):
            raise ValueError("beta must be in (0, 1)")
        if type(patience) is not int or patience <= 0:
            raise ValueError("patience must be > 0")
        if isinstance(reduce_factor, bool) or not isinstance(reduce_factor, (int, float)) or not math.isfinite(float(reduce_factor)):
            raise ValueError("reduce_factor must be finite")
        if not 0 < reduce_factor < 1:
            raise ValueError("reduce_factor must be in (0, 1)")
        if isinstance(min_lr, bool) or not isinstance(min_lr, (int, float)) or not math.isfinite(float(min_lr)) or min_lr < 0:
            raise ValueError("min_lr must be finite and non-negative")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        if type(confidence_window) is not int or confidence_window < 2:
            raise ValueError("confidence_window must be >= 2")
        if not isinstance(direction, str) or direction not in {"min", "max"}:
            raise ValueError("direction must be 'min' or 'max'")
        if not isinstance(metric, str) or not metric:
            raise ValueError("metric must be a non-empty string")
        self.alpha = alpha
        self.beta = beta
        self.patience = patience
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr
        self.metric = metric
        self.direction = direction
        self.min_confidence = min_confidence
        self.confidence_window = confidence_window
        self._set_checkpoint_config({
            "alpha": alpha,
            "beta": beta,
            "patience": patience,
            "reduce_factor": reduce_factor,
            "min_lr": min_lr,
            "metric": metric,
            "direction": direction,
            "min_confidence": min_confidence,
            "confidence_window": confidence_window,
        })

        self._level: float | None = None
        self._trend: float | None = None
        self._degradation_count: int = 0
        self._trend_history: list[float] = []

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "configuration": {
                "alpha": self.alpha,
                "beta": self.beta,
                "patience": self.patience,
                "reduce_factor": self.reduce_factor,
                "min_lr": self.min_lr,
                "metric": self.metric,
                "direction": self.direction,
                "min_confidence": self.min_confidence,
                "confidence_window": self.confidence_window,
            },
            "level": self._level,
            "trend": self._trend,
            "degradation_count": self._degradation_count,
            "trend_history": list(self._trend_history),
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "configuration", "level", "trend", "degradation_count", "trend_history"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        config = state["configuration"]
        expected = {
            "alpha", "beta", "patience", "reduce_factor", "min_lr", "metric", "direction",
            "min_confidence", "confidence_window",
        }
        if not isinstance(config, dict) or set(config) != expected:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint configuration is invalid")
        for key in ("alpha", "beta", "reduce_factor", "min_lr", "min_confidence"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"ExponentialSmoothingLRAgent checkpoint {key} must be finite")
        if not 0 < config["alpha"] < 1 or not 0 < config["beta"] < 1:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint smoothing factors are invalid")
        if type(config["patience"]) is not int or config["patience"] <= 0:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint patience is invalid")
        if not 0 < config["reduce_factor"] < 1 or config["min_lr"] < 0:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint LR configuration is invalid")
        if not 0 <= config["min_confidence"] <= 1:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint min_confidence is invalid")
        if type(config["confidence_window"]) is not int or config["confidence_window"] < 2:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint confidence_window is invalid")
        if not isinstance(config["metric"], str) or not config["metric"]:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint metric is invalid")
        if not isinstance(config["direction"], str) or config["direction"] not in {"min", "max"}:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint direction is invalid")
        for key in ("level", "trend"):
            value = state[key]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
            ):
                raise ValueError(f"ExponentialSmoothingLRAgent checkpoint {key} must be finite or null")
        if (state["level"] is None) != (state["trend"] is None):
            raise ValueError("ExponentialSmoothingLRAgent checkpoint level and trend must be set together")
        if type(state["degradation_count"]) is not int or state["degradation_count"] < 0:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint degradation_count is invalid")
        history = state["trend_history"]
        if not isinstance(history, list) or len(history) > config["confidence_window"]:
            raise ValueError("ExponentialSmoothingLRAgent checkpoint trend_history is invalid")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
            for value in history
        ):
            raise ValueError("ExponentialSmoothingLRAgent checkpoint trend_history must contain finite numbers")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        for key, value in state["configuration"].items():
            setattr(self, key, value)
        self._level = state["level"]
        self._trend = state["trend"]
        self._degradation_count = state["degradation_count"]
        self._trend_history = [float(value) for value in state["trend_history"]]

    def observe(self, state: TrainingState) -> None:
        value = state.metric(self.metric)
        if value is None:
            return
        v = float(value)
        if self._level is None:
            self._level = v
            self._trend = 0.0
            return
        # Holt's linear trend method (single exponential smoothing with trend)
        prev_level = self._level
        assert self._trend is not None
        self._level = self.alpha * v + (1 - self.alpha) * (prev_level + self._trend)
        self._trend = self.beta * (self._level - prev_level) + (1 - self.beta) * self._trend
        self._trend_history.append(self._trend)
        self._trend_history = self._trend_history[-self.confidence_window :]

    def _predicted_next(self) -> float | None:
        if self._level is None or self._trend is None:
            return None
        return self._level + self._trend

    def confidence(self) -> float:
        """Confidence in the forecast, in ``[0, 1]``.

        A volatile trend estimate implies an unreliable extrapolation. The
        confidence is ``1 / (1 + normalized_trend_std)`` where the standard
        deviation of recent trend estimates is normalized by the current level
        scale, making it invariant to the metric's magnitude.
        """
        if len(self._trend_history) < 2 or self._level is None:
            return 1.0
        mean = sum(self._trend_history) / len(self._trend_history)
        var = sum((t - mean) ** 2 for t in self._trend_history) / len(self._trend_history)
        std = math.sqrt(var)
        scale = abs(self._level) if self._level != 0 else 1.0
        return 1.0 / (1.0 + std / scale)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        predicted = self._predicted_next()
        if predicted is None:
            return None

        # Determine if the predicted value is worse than the current level
        if self.direction == "min":
            is_degrading = predicted > self._level  # type: ignore[operator]
        else:
            is_degrading = predicted < self._level  # type: ignore[operator]

        if is_degrading:
            self._degradation_count += 1
        else:
            self._degradation_count = 0

        if self._degradation_count < self.patience:
            return None

        confidence = self.confidence()
        if confidence < self.min_confidence:
            return None

        next_lr = max(self.min_lr, current_lr * self.reduce_factor)
        if next_lr == current_lr:
            return None

        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"{self.metric} predicted to degrade "
                f"({self._level:.3e} → {predicted:.3e}) "
                f"for {self._degradation_count} steps "
                f"(confidence={confidence:.2f}); reducing LR"
            ),
            payload={"learning_rate": next_lr, "confidence": confidence},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "exponential smoothing trend prediction for proactive LR adjustment",
            "actions": ["adjust_learning_rate"],
            "metric": self.metric,
            "direction": self.direction,
            "alpha": self.alpha,
            "beta": self.beta,
            "patience": self.patience,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "min_confidence": self.min_confidence,
            "confidence_window": self.confidence_window,
        }
