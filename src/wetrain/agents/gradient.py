"""Gradient-signal-aware agents for adaptive training control.

This module implements two agents that reason about the *statistics* of the
optimization signal rather than a single scalar metric:

- ``GradientNoiseScaleAgent``: estimates the relative gradient noise (the
  squared coefficient of variation of the observed gradient norm) — a
  lightweight, scalar-only proxy for the gradient noise scale described by
  McCandlish et al. (2018), *An Empirical Model of Large-Batch Training*.
  When the noise-to-signal ratio stays high, SGD steps are dominated by noise
  and a smaller learning rate stabilizes training.
- ``MultivariateCovarianceAgent``: jointly monitors a primary metric (loss)
  and a secondary signal (gradient norm). When the loss is degrading *and*
  moves together with a rising gradient norm (positive covariance), the run is
  diverging and the learning rate is reduced.

Both agents act through the existing ``set_learning_rate`` mutation surface so
they compose with the reactive/predictive LR agents under ``AgentOrchestrator``.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from .base import AgentDecision, BaseAgent


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _variance(values: list[float], mean: float | None = None) -> float:
    """Population variance of ``values`` (0.0 for fewer than two samples)."""
    if len(values) < 2:
        return 0.0
    m = _mean(values) if mean is None else mean
    return sum((v - m) ** 2 for v in values) / len(values)


class GradientClipAgent(BaseAgent):
    """Enable native gradient clipping after an observed norm crosses a limit."""

    name = "gradient-clip-agent"

    def __init__(self, max_norm: float, *, trigger_norm: float | None = None) -> None:
        if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)) or not isfinite(max_norm) or max_norm <= 0:
            raise ValueError("GradientClipAgent.max_norm must be finite and > 0")
        trigger = max_norm if trigger_norm is None else trigger_norm
        if isinstance(trigger, bool) or not isinstance(trigger, (int, float)) or not isfinite(trigger) or trigger <= 0:
            raise ValueError("GradientClipAgent.trigger_norm must be finite and > 0")
        self.max_norm = float(max_norm)
        self.trigger_norm = float(trigger)
        self._set_checkpoint_config({"max_norm": self.max_norm, "trigger_norm": self.trigger_norm})

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        gradient_norm = state.metric("gradient_norm")
        if gradient_norm is None or not isfinite(gradient_norm) or gradient_norm <= self.trigger_norm:
            return None
        current = state.optimization.get("max_grad_norm")
        if current is not None:
            try:
                if float(current) == self.max_norm:
                    return None
            except (TypeError, ValueError):
                pass
        return AgentDecision(
            action="adjust_max_grad_norm",
            reason=f"gradient norm {gradient_norm:.4g} exceeded trigger {self.trigger_norm:.4g}",
            payload={"max_grad_norm": self.max_norm},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_max_grad_norm(float(decision.payload["max_grad_norm"]))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "enable gradient clipping after the observed gradient norm crosses a threshold",
            "actions": ["adjust_max_grad_norm"],
            "max_norm": self.max_norm,
            "trigger_norm": self.trigger_norm,
        }

class GradientNoiseScaleAgent(BaseAgent):
    """Reduce the learning rate when gradient noise dominates the signal.

    The agent maintains a sliding window of observed gradient norms and
    estimates a relative noise scale as the squared coefficient of variation::

        noise_scale = Var(||g||) / mean(||g||)^2

    A large value means the gradient magnitude fluctuates strongly relative to
    its average, i.e. individual steps are noisy. When the estimate stays above
    ``threshold`` for ``patience`` consecutive decisions, the learning rate is
    reduced by ``reduce_factor`` (bounded below by ``min_lr``). The estimated
    noise scale and the batch-size scale that would restore a target noise
    level are surfaced in the decision payload as advisory diagnostics.

    Parameters
    ----------
    window:
        Number of recent gradient-norm samples used for the estimate (>= 2).
    threshold:
        Noise-scale value above which gradients are considered too noisy.
    patience:
        Consecutive high-noise decisions required before acting.
    reduce_factor:
        Multiplier applied to the learning rate when acting.
    min_lr:
        Floor below which the learning rate will not be reduced.
    metric:
        Name of the gradient-norm metric to monitor.
    """

    name = "gradient-noise-scale-agent"

    def __init__(
        self,
        window: int = 10,
        threshold: float = 1.0,
        patience: int = 3,
        reduce_factor: float = 0.5,
        min_lr: float = 1e-5,
        *,
        metric: str = "gradient_norm",
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        if patience <= 0:
            raise ValueError("patience must be > 0")
        if not (0 < reduce_factor < 1):
            raise ValueError("reduce_factor must be in (0, 1)")
        self.window = window
        self.threshold = threshold
        self.patience = patience
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr
        self.metric = metric
        self._set_checkpoint_config({
            "window": self.window,
            "threshold": self.threshold,
            "patience": self.patience,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "metric": self.metric,
        })

        self._samples: list[float] = []
        self._high_noise_count = 0

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "configuration": {
                "window": self.window,
                "threshold": self.threshold,
                "patience": self.patience,
                "reduce_factor": self.reduce_factor,
                "min_lr": self.min_lr,
                "metric": self.metric,
            },
            "samples": list(self._samples),
            "high_noise_count": self._high_noise_count,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "configuration", "samples", "high_noise_count"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("GradientNoiseScaleAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        config = state["configuration"]
        if not isinstance(config, dict) or set(config) != {
            "window", "threshold", "patience", "reduce_factor", "min_lr", "metric"
        }:
            raise ValueError("GradientNoiseScaleAgent checkpoint configuration is invalid")
        if type(config["window"]) is not int or config["window"] < 2:
            raise ValueError("GradientNoiseScaleAgent checkpoint window is invalid")
        if type(config["patience"]) is not int or config["patience"] <= 0:
            raise ValueError("GradientNoiseScaleAgent checkpoint patience is invalid")
        for key in ("threshold", "reduce_factor", "min_lr"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"GradientNoiseScaleAgent checkpoint {key} must be finite")
        if config["threshold"] <= 0 or not 0 < config["reduce_factor"] < 1 or config["min_lr"] < 0:
            raise ValueError("GradientNoiseScaleAgent checkpoint numeric configuration is out of range")
        if not isinstance(config["metric"], str) or not config["metric"]:
            raise ValueError("GradientNoiseScaleAgent checkpoint metric is invalid")
        samples = state["samples"]
        if not isinstance(samples, list) or len(samples) > config["window"]:
            raise ValueError("GradientNoiseScaleAgent checkpoint samples are invalid")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
               for value in samples):
            raise ValueError("GradientNoiseScaleAgent checkpoint samples must contain finite numbers")
        if type(state["high_noise_count"]) is not int or state["high_noise_count"] < 0:
            raise ValueError("GradientNoiseScaleAgent checkpoint high_noise_count is invalid")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        for key, value in state["configuration"].items():
            setattr(self, key, value)
        self._samples = [float(value) for value in state["samples"]]
        self._high_noise_count = state["high_noise_count"]

    def observe(self, state: TrainingState) -> None:
        value = state.metric(self.metric)
        if value is None:
            return
        self._samples.append(float(value))
        self._samples = self._samples[-self.window :]

    def noise_scale(self) -> float | None:
        """Return the current relative gradient noise estimate, if available."""
        if len(self._samples) < 2:
            return None
        mean = _mean(self._samples)
        if mean == 0.0:
            return None
        return _variance(self._samples, mean) / (mean * mean)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        estimate = self.noise_scale()
        if estimate is None:
            return None

        if estimate > self.threshold:
            self._high_noise_count += 1
        else:
            self._high_noise_count = 0

        if self._high_noise_count < self.patience:
            return None

        next_lr = max(self.min_lr, current_lr * self.reduce_factor)
        if next_lr == current_lr:
            return None

        # Batch-size scale that would bring the noise estimate back to threshold
        # (noise scale is inversely proportional to batch size).
        recommended_batch_scale = estimate / self.threshold
        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"gradient noise scale {estimate:.3f} > {self.threshold:.3f} "
                f"for {self._high_noise_count} steps; reducing LR"
            ),
            payload={
                "learning_rate": next_lr,
                "noise_scale": estimate,
                "recommended_batch_scale": recommended_batch_scale,
            },
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when gradient noise dominates the signal",
            "actions": ["adjust_learning_rate"],
            "metric": self.metric,
            "window": self.window,
            "threshold": self.threshold,
            "patience": self.patience,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
        }


class MultivariateCovarianceAgent(BaseAgent):
    """Reduce the learning rate when loss and gradient norm diverge together.

    Rather than looking at a single metric, this agent tracks a primary metric
    (loss) alongside a secondary signal (gradient norm) over a sliding window.
    It acts when two conditions hold simultaneously:

    1. the primary metric is *degrading* (per ``direction``), and
    2. the primary metric and the secondary signal have a positive covariance
       above ``covariance_threshold`` — i.e. as the loss rises the gradient
       norm rises with it, a classic signature of a diverging optimizer.

    Coupling the two signals avoids reacting to benign loss noise that is not
    accompanied by a gradient blow-up.

    Parameters
    ----------
    window:
        Number of paired samples used to estimate the trend and covariance.
    metric:
        Primary metric name (typically ``"loss"``).
    secondary_metric:
        Secondary signal name (typically ``"gradient_norm"``).
    direction:
        ``"min"`` if lower is better for the primary metric, else ``"max"``.
    covariance_threshold:
        Minimum positive covariance between the two signals required to act.
    reduce_factor:
        Multiplier applied to the learning rate when acting.
    min_lr:
        Floor below which the learning rate will not be reduced.
    """

    name = "multivariate-covariance-agent"

    def __init__(
        self,
        window: int = 5,
        *,
        metric: str = "loss",
        secondary_metric: str = "gradient_norm",
        direction: str = "min",
        covariance_threshold: float = 0.0,
        reduce_factor: float = 0.5,
        min_lr: float = 1e-5,
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        if direction not in {"min", "max"}:
            raise ValueError("direction must be 'min' or 'max'")
        if covariance_threshold < 0:
            raise ValueError("covariance_threshold must be >= 0")
        if not (0 < reduce_factor < 1):
            raise ValueError("reduce_factor must be in (0, 1)")
        self.window = window
        self.metric = metric
        self.secondary_metric = secondary_metric
        self.direction = direction
        self.covariance_threshold = covariance_threshold
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr

        self._primary: list[float] = []
        self._secondary: list[float] = []
        self._set_checkpoint_config({
            "window": self.window,
            "metric": self.metric,
            "secondary_metric": self.secondary_metric,
            "direction": self.direction,
            "covariance_threshold": self.covariance_threshold,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
        })

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "configuration": {
                "window": self.window,
                "metric": self.metric,
                "secondary_metric": self.secondary_metric,
                "direction": self.direction,
                "covariance_threshold": self.covariance_threshold,
                "reduce_factor": self.reduce_factor,
                "min_lr": self.min_lr,
            },
            "primary": list(self._primary),
            "secondary": list(self._secondary),
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "configuration", "primary", "secondary"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("MultivariateCovarianceAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        config = state["configuration"]
        expected = {
            "window", "metric", "secondary_metric", "direction", "covariance_threshold", "reduce_factor", "min_lr"
        }
        if not isinstance(config, dict) or set(config) != expected:
            raise ValueError("MultivariateCovarianceAgent checkpoint configuration is invalid")
        if type(config["window"]) is not int or config["window"] < 2:
            raise ValueError("MultivariateCovarianceAgent checkpoint window is invalid")
        if not all(isinstance(config[key], str) and config[key] for key in ("metric", "secondary_metric")):
            raise ValueError("MultivariateCovarianceAgent checkpoint metric names are invalid")
        if not isinstance(config["direction"], str) or config["direction"] not in {"min", "max"}:
            raise ValueError("MultivariateCovarianceAgent checkpoint direction is invalid")
        for key in ("covariance_threshold", "reduce_factor", "min_lr"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"MultivariateCovarianceAgent checkpoint {key} must be finite")
        if config["covariance_threshold"] < 0 or not 0 < config["reduce_factor"] < 1 or config["min_lr"] < 0:
            raise ValueError("MultivariateCovarianceAgent checkpoint numeric configuration is out of range")
        primary, secondary = state["primary"], state["secondary"]
        if not isinstance(primary, list) or not isinstance(secondary, list):
            raise ValueError("MultivariateCovarianceAgent checkpoint samples must be lists")
        if len(primary) != len(secondary) or len(primary) > config["window"]:
            raise ValueError("MultivariateCovarianceAgent checkpoint sample windows are inconsistent")
        for values in (primary, secondary):
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
                   for value in values):
                raise ValueError("MultivariateCovarianceAgent checkpoint samples must contain finite numbers")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        for key, value in state["configuration"].items():
            setattr(self, key, value)
        self._primary = [float(value) for value in state["primary"]]
        self._secondary = [float(value) for value in state["secondary"]]

    def observe(self, state: TrainingState) -> None:
        primary = state.metric(self.metric)
        secondary = state.metric(self.secondary_metric)
        if primary is None or secondary is None:
            return
        self._primary.append(float(primary))
        self._secondary.append(float(secondary))
        self._primary = self._primary[-self.window :]
        self._secondary = self._secondary[-self.window :]

    def _covariance(self) -> float | None:
        if len(self._primary) < self.window or len(self._secondary) < self.window:
            return None
        mean_p = _mean(self._primary)
        mean_s = _mean(self._secondary)
        return sum(
            (p - mean_p) * (s - mean_s)
            for p, s in zip(self._primary, self._secondary, strict=True)
        ) / len(self._primary)

    def _primary_trend(self) -> float:
        return (self._primary[-1] - self._primary[0]) / (len(self._primary) - 1)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        covariance = self._covariance()
        if covariance is None:
            return None

        trend = self._primary_trend()
        is_degrading = trend > 0 if self.direction == "min" else trend < 0
        if not is_degrading:
            return None
        if covariance <= self.covariance_threshold:
            return None

        next_lr = max(self.min_lr, current_lr * self.reduce_factor)
        if next_lr == current_lr:
            return None

        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"{self.metric} degrading (slope={trend:.3e}) with positive "
                f"cov({self.metric},{self.secondary_metric})={covariance:.3e}; reducing LR"
            ),
            payload={"learning_rate": next_lr, "covariance": covariance},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when loss and gradient norm diverge together",
            "actions": ["adjust_learning_rate"],
            "metric": self.metric,
            "secondary_metric": self.secondary_metric,
            "direction": self.direction,
            "window": self.window,
            "covariance_threshold": self.covariance_threshold,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
        }
