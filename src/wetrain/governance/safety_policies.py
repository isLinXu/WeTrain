"""Learning-rate scheduling and stopping policies.

These agents encode conservative training policies — warmup ramps, early
stopping, and plateau-driven LR decay — that shape the run rather than react to
acute instability (see :mod:`wetrain.safety_guards` for the latter).
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..agents import AgentDecision, BaseAgent
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState


class WarmupLRAgent(BaseAgent):
    """Linearly ramp learning rate during the first training steps."""

    name = "warmup-lr-agent"

    def __init__(
        self,
        warmup_steps: int,
        *,
        start_lr: float | None = None,
        target_lr: float | None = None,
    ) -> None:
        if warmup_steps <= 0:
            raise ValueError("WarmupLRAgent.warmup_steps must be greater than 0.")
        self.warmup_steps = warmup_steps
        self.start_lr = start_lr
        self.target_lr = target_lr
        self._anchored_target_lr: float | None = None  # P0 fix: anchor on first observe
        self._last_action_step: int | None = None
        self._set_checkpoint_config({
            "warmup_steps": self.warmup_steps,
            "start_lr": self.start_lr,
            "target_lr": self.target_lr,
        })

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "anchored_target_lr": self._anchored_target_lr,
            "last_action_step": self._last_action_step,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "anchored_target_lr", "last_action_step"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("WarmupLRAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        target_lr = state["anchored_target_lr"]
        if target_lr is not None and (
            isinstance(target_lr, bool) or not isinstance(target_lr, (int, float))
            or not isfinite(float(target_lr)) or target_lr <= 0
        ):
            raise ValueError("WarmupLRAgent checkpoint anchored_target_lr must be finite and positive or null")
        last_step = state["last_action_step"]
        if last_step is not None and (type(last_step) is not int or last_step < 0):
            raise ValueError("WarmupLRAgent checkpoint last_action_step must be non-negative or null")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        self._anchored_target_lr = (
            None if state["anchored_target_lr"] is None else float(state["anchored_target_lr"])
        )
        self._last_action_step = state["last_action_step"]

    def observe(self, state: TrainingState) -> None:
        # P0 fix: anchor the target LR to the *first* observed learning rate so
        # that warmup doesn't chase a decaying LR caused by other agents. Without
        # this, WarmupLRAgent with target_lr=None re-reads current_lr every step,
        # and if AdaptiveLRAgent or PlateauLRDecay has already reduced it, the
        # warmup ramp converges toward the reduced value instead of the original.
        if self._anchored_target_lr is None and self.target_lr is None:
            current = state.learning_rate
            if current is not None and current > 0:
                self._anchored_target_lr = float(current)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.step <= 0 or state.step > self.warmup_steps:
            return None
        if self._last_action_step == state.step:
            return None
        current_lr = state.learning_rate
        # P0 fix: use anchored target if target_lr was not explicitly set.
        if self.target_lr is not None:
            target_lr = self.target_lr
        elif self._anchored_target_lr is not None:
            target_lr = self._anchored_target_lr
        else:
            if current_lr is None:
                return None
            target_lr = current_lr
        if target_lr is None:
            return None
        start_lr = self.start_lr if self.start_lr is not None else target_lr / float(self.warmup_steps)
        progress = min(max(state.step, 1), self.warmup_steps) / float(self.warmup_steps)
        next_lr = start_lr + (target_lr - start_lr) * progress
        if current_lr is not None and abs(float(current_lr) - next_lr) <= 1e-12:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"warmup step {state.step}/{self.warmup_steps}",
            payload={"learning_rate": float(next_lr)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        self._last_action_step = mutations.state.step
        mutations.set_diagnostic("lr_warmup_active", mutations.state.step < self.warmup_steps)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "linearly ramp learning rate during warmup",
            "actions": ["adjust_learning_rate"],
            "warmup_steps": self.warmup_steps,
            "start_lr": self.start_lr,
            "target_lr": self.target_lr,
        }


class EarlyStoppingAgent(BaseAgent):
    """Stop a run when the primary metric plateaus for a patience window.

    P2 fix: when a ``PlateauLRDecayAgent`` (or any agent emitting
    ``adjust_learning_rate``) fires, this agent's patience clock is reset so
    the model gets a fair window to recover with the new learning rate.
    Without this, LR decay causes a loss plateau that immediately triggers
    early stopping, forming a pathological feedback loop.
    """

    name = "early-stopping-agent"

    def __init__(
        self,
        *,
        metric: str = "loss",
        direction: str = "min",
        patience: int = 5,
        min_delta: float = 0.0,
        min_steps: int = 0,
        reset_on_lr_decay: bool = True,
    ) -> None:
        if direction not in {"min", "max"}:
            raise ValueError("EarlyStoppingAgent.direction must be 'min' or 'max'.")
        if patience <= 0:
            raise ValueError("EarlyStoppingAgent.patience must be greater than 0.")
        self.metric = metric
        self.direction = direction
        self.patience = patience
        self.min_delta = min_delta
        self.min_steps = max(0, min_steps)
        # P2 fix: reset patience clock when another agent adjusts the LR.
        self.reset_on_lr_decay = reset_on_lr_decay
        self._best_value: float | None = None
        self._best_step: int = 0
        self._last_seen_lr: float | None = None
        self._done = False
        self._set_checkpoint_config({
            "metric": self.metric,
            "direction": self.direction,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "min_steps": self.min_steps,
            "reset_on_lr_decay": self.reset_on_lr_decay,
        })

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "best_value": self._best_value,
            "best_step": self._best_step,
            "last_seen_lr": self._last_seen_lr,
            "done": self._done,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "best_value", "best_step", "last_seen_lr", "done"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("EarlyStoppingAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        for key in ("best_value", "last_seen_lr"):
            value = state[key]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
            ):
                raise ValueError(f"EarlyStoppingAgent checkpoint {key} must be finite or null")
        if type(state["best_step"]) is not int or state["best_step"] < 0:
            raise ValueError("EarlyStoppingAgent checkpoint best_step must be non-negative")
        if type(state["done"]) is not bool:
            raise ValueError("EarlyStoppingAgent checkpoint done must be boolean")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        self._best_value = None if state["best_value"] is None else float(state["best_value"])
        self._best_step = state["best_step"]
        self._last_seen_lr = None if state["last_seen_lr"] is None else float(state["last_seen_lr"])
        self._done = state["done"]

    def observe(self, state: TrainingState) -> None:
        value = state.metric(self.metric)
        if value is None:
            return
        value = float(value)
        # P2 fix: detect LR change and reset patience clock.
        if self.reset_on_lr_decay:
            current_lr = state.learning_rate
            if current_lr is not None and self._last_seen_lr is not None:
                if abs(float(current_lr) - self._last_seen_lr) > 1e-12:
                    # LR was changed by another agent — reset best tracking so
                    # the model gets a fresh patience window at the new LR.
                    self._best_value = None
                    self._best_step = state.step
            if current_lr is not None:
                self._last_seen_lr = float(current_lr)
        if self._best_value is None or self._is_improvement(value, self._best_value):
            self._best_value = value
            self._best_step = state.step

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if self._done or self._best_value is None:
            return None
        if state.step < self.min_steps:
            return None
        stalled_steps = state.step - self._best_step
        if stalled_steps < self.patience:
            return None
        return AgentDecision(
            action="stop_training",
            reason=f"{self.metric} did not improve for {stalled_steps} steps",
            payload={
                "metric": self.metric,
                "best_value": self._best_value,
                "best_step": float(self._best_step),
                "stalled_steps": float(stalled_steps),
            },
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.request_stop(
            decision.reason,
            status="max_steps_reached",
            diagnostics={"early_stop": dict(decision.payload)},
        )
        self._done = True

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "stop training when the monitored metric plateaus",
            "actions": ["stop_training"],
            "metric": self.metric,
            "direction": self.direction,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "min_steps": self.min_steps,
            "reset_on_lr_decay": self.reset_on_lr_decay,
        }

    def _is_improvement(self, value: float, best: float) -> bool:
        if self.direction == "min":
            return value < best - self.min_delta
        return value > best + self.min_delta


class PlateauLRDecayAgent(BaseAgent):
    """Decay the learning rate when the monitored metric plateaus.

    This is the agent-native equivalent of
    :class:`torch.optim.lr_scheduler.ReduceLROnPlateau`. Where
    :class:`EarlyStoppingAgent` *stops* a run after the metric stalls,
    ``PlateauLRDecayAgent`` instead *reduces the learning rate* by a factor and
    lets training continue, often recovering progress that a fixed LR would have
    plateaued on.

    The agent tracks the best observed value with a ``min_delta`` tolerance
    (matching PyTorch semantics). After ``patience`` steps without improvement
    it emits an ``adjust_learning_rate`` decision multiplying the current LR by
    ``factor``, clamped at ``min_lr``. A ``cooldown_steps`` window after each
    decay prevents back-to-back reductions, and ``patience`` is measured from
    the most recent decay so the metric gets a fair chance to recover.
    """

    name = "plateau-lr-decay-agent"

    def __init__(
        self,
        *,
        metric: str = "loss",
        direction: str = "min",
        patience: int = 5,
        factor: float = 0.5,
        min_delta: float = 0.0,
        min_lr: float = 1e-6,
        cooldown_steps: int = 0,
        min_steps: int = 0,
    ) -> None:
        if direction not in {"min", "max"}:
            raise ValueError("PlateauLRDecayAgent.direction must be 'min' or 'max'.")
        if patience <= 0:
            raise ValueError("PlateauLRDecayAgent.patience must be greater than 0.")
        if not 0 < factor < 1:
            raise ValueError("PlateauLRDecayAgent.factor must be between 0 and 1.")
        if min_lr < 0:
            raise ValueError("PlateauLRDecayAgent.min_lr must be non-negative.")
        self.metric = metric
        self.direction = direction
        self.patience = patience
        self.factor = factor
        self.min_delta = min_delta
        self.min_lr = min_lr
        self.cooldown_steps = max(0, cooldown_steps)
        self.min_steps = max(0, min_steps)
        self._best_value: float | None = None
        self._best_step: int = 0
        self._last_decay_step: int | None = None
        self._stalled_updates: int = 0
        self.decay_count = 0
        self._set_checkpoint_config({
            "metric": self.metric,
            "direction": self.direction,
            "patience": self.patience,
            "factor": self.factor,
            "min_delta": self.min_delta,
            "min_lr": self.min_lr,
            "cooldown_steps": self.cooldown_steps,
            "min_steps": self.min_steps,
        })

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "best_value": self._best_value,
            "best_step": self._best_step,
            "last_decay_step": self._last_decay_step,
            "stalled_updates": self._stalled_updates,
            "decay_count": self.decay_count,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        required_keys = {
            "schema_version", "base_state", "best_value", "best_step", "last_decay_step", "decay_count"
        }
        allowed_keys = required_keys | {"stalled_updates"}
        if (
            not isinstance(state, dict)
            or not required_keys.issubset(state)
            or not set(state).issubset(allowed_keys)
            or type(state["schema_version"]) is not int
            or state["schema_version"] != 1
        ):
            raise ValueError("PlateauLRDecayAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        value = state["best_value"]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
        ):
            raise ValueError("PlateauLRDecayAgent checkpoint best_value must be finite or null")
        for key in ("best_step", "decay_count"):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(f"PlateauLRDecayAgent checkpoint {key} must be non-negative")
        if "stalled_updates" in state and (type(state["stalled_updates"]) is not int or state["stalled_updates"] < 0):
            raise ValueError("PlateauLRDecayAgent checkpoint stalled_updates must be non-negative")
        last_step = state["last_decay_step"]
        if last_step is not None and (type(last_step) is not int or last_step < 0):
            raise ValueError("PlateauLRDecayAgent checkpoint last_decay_step must be non-negative or null")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        self._best_value = None if state["best_value"] is None else float(state["best_value"])
        self._best_step = state["best_step"]
        self._last_decay_step = state["last_decay_step"]
        self._stalled_updates = int(state.get("stalled_updates", 0))
        self.decay_count = state["decay_count"]

    def observe(self, state: TrainingState) -> None:
        if not state.metric_is_fresh(self.metric):
            return
        value = state.metric(self.metric)
        if value is None:
            return
        value = float(value)
        if not isfinite(value):
            return
        if self._best_value is None or self._is_improvement(value, self._best_value):
            self._best_value = value
            self._best_step = state.step
            self._stalled_updates = 0
        else:
            self._stalled_updates += 1

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if self._best_value is None or state.step < self.min_steps:
            return None
        if not state.metric_is_fresh(self.metric):
            return None
        current_lr = state.learning_rate
        if current_lr is None or float(current_lr) <= self.min_lr:
            return None
        # Honor cooldown after a decay before counting fresh patience.
        if self._last_decay_step is not None and state.step - self._last_decay_step < self.cooldown_steps:
            return None
        if state.updated_metrics is not None:
            stalled_steps = self._stalled_updates
        else:
            # Measure stalled steps from the later of best-step / last-decay-step so
            # the metric gets a fresh patience window to recover after each decay.
            reference_step = self._best_step
            if self._last_decay_step is not None:
                reference_step = max(reference_step, self._last_decay_step)
            stalled_steps = state.step - reference_step
        if stalled_steps < self.patience:
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.factor)
        if next_lr >= float(current_lr):
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"{self.metric} plateaued for {stalled_steps} steps; decaying lr by {self.factor}",
            payload={
                "learning_rate": next_lr,
                "previous_learning_rate": float(current_lr),
                "metric": self.metric,
                "best_value": self._best_value,
                "stalled_steps": float(stalled_steps),
            },
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        self._last_decay_step = mutations.state.step
        self._stalled_updates = 0
        self.decay_count += 1
        mutations.set_diagnostic("plateau_lr_decay", dict(decision.payload))
        mutations.set_diagnostic("plateau_lr_decay_count", self.decay_count)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when the monitored metric plateaus",
            "actions": ["adjust_learning_rate"],
            "metric": self.metric,
            "direction": self.direction,
            "patience": self.patience,
            "factor": self.factor,
            "min_delta": self.min_delta,
            "min_lr": self.min_lr,
            "cooldown_steps": self.cooldown_steps,
            "min_steps": self.min_steps,
        }

    def _is_improvement(self, value: float, best: float) -> bool:
        if self.direction == "min":
            return value < best - self.min_delta
        return value > best + self.min_delta
