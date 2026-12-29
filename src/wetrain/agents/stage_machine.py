"""Multi-phase training policy agent (warmup → plateau → reduce → recover).

Layers a *policy* FSM on top of :class:`StatefulAgent`'s action lifecycle FSM:

* ``AgentState``: IDLE → OBSERVING → ACTING → COOLDOWN (action cadence)
* ``PolicyPhase``: WARMUP → PLATEAU_WATCH → AGGRESSIVE_REDUCE → RECOVER

Only safe LR write-back (``adjust_learning_rate``) is emitted so
``InterventionPolicy.learning_rate(...)`` governs budgets/bounds as usual.
Phase status is published to ``state.diagnostics["stage_machine"]`` for
read-only inter-agent sharing.
"""

from __future__ import annotations

from enum import Enum
from math import isfinite
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..orchestration.agent_shared import AgentSnapshot, SharedTopic, StageMachineSharedPayload
from .base import AgentDecision, AgentState, StatefulAgent


class PolicyPhase(str, Enum):
    """Training-policy phases for :class:`StageMachineAgent`."""

    WARMUP = "warmup"
    PLATEAU_WATCH = "plateau_watch"
    AGGRESSIVE_REDUCE = "aggressive_reduce"
    RECOVER = "recover"


_PHASE_TRANSITIONS: dict[PolicyPhase, frozenset[PolicyPhase]] = {
    PolicyPhase.WARMUP: frozenset({PolicyPhase.PLATEAU_WATCH}),
    PolicyPhase.PLATEAU_WATCH: frozenset({PolicyPhase.AGGRESSIVE_REDUCE}),
    PolicyPhase.AGGRESSIVE_REDUCE: frozenset({PolicyPhase.RECOVER, PolicyPhase.PLATEAU_WATCH}),
    PolicyPhase.RECOVER: frozenset({PolicyPhase.PLATEAU_WATCH, PolicyPhase.AGGRESSIVE_REDUCE}),
}


class StageMachineAgent(StatefulAgent):
    """Finite-state learning-rate policy spanning warmup / plateau / reduce / recover.

    Typical wiring::

        Experiment("fsm")
            .interventions(InterventionPolicy.learning_rate(...))
            .agent(StageMachineAgent(warmup_steps=50, plateau_patience=5))
    """

    name = "stage-machine-agent"

    def __init__(
        self,
        *,
        warmup_steps: int = 10,
        plateau_patience: int = 5,
        recover_patience: int = 5,
        mild_factor: float = 0.5,
        aggressive_factor: float = 0.25,
        enable_mild_reduce: bool = False,
        min_delta: float = 1e-4,
        min_lr: float = 1e-5,
        max_lr: float | None = None,
        start_lr: float | None = None,
        target_lr: float | None = None,
        metric: str = "loss",
        direction: str = "min",
        cooldown_steps: int = 2,
        window: int | None = None,
    ) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        if warmup_steps < 0:
            raise ValueError("StageMachineAgent.warmup_steps must be >= 0.")
        if plateau_patience <= 0:
            raise ValueError("StageMachineAgent.plateau_patience must be > 0.")
        if recover_patience <= 0:
            raise ValueError("StageMachineAgent.recover_patience must be > 0.")
        if not 0 < mild_factor < 1:
            raise ValueError("StageMachineAgent.mild_factor must be in (0, 1).")
        if not 0 < aggressive_factor < 1:
            raise ValueError("StageMachineAgent.aggressive_factor must be in (0, 1).")
        if direction not in {"min", "max"}:
            raise ValueError("StageMachineAgent.direction must be 'min' or 'max'.")
        if min_lr < 0:
            raise ValueError("StageMachineAgent.min_lr must be non-negative.")
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("StageMachineAgent.window must be a positive integer or null.")

        self.warmup_steps = int(warmup_steps)
        self.plateau_patience = int(plateau_patience)
        self.recover_patience = int(recover_patience)
        self.mild_factor = float(mild_factor)
        self.aggressive_factor = float(aggressive_factor)
        self.enable_mild_reduce = bool(enable_mild_reduce)
        self.min_delta = float(min_delta)
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr) if max_lr is not None else None
        self.start_lr = start_lr
        self.target_lr = target_lr
        self.metric = metric
        self.direction = direction
        self.window = window
        self._set_checkpoint_config({
            "warmup_steps": self.warmup_steps,
            "plateau_patience": self.plateau_patience,
            "recover_patience": self.recover_patience,
            "mild_factor": self.mild_factor,
            "aggressive_factor": self.aggressive_factor,
            "enable_mild_reduce": self.enable_mild_reduce,
            "min_delta": self.min_delta,
            "min_lr": self.min_lr,
            "max_lr": self.max_lr,
            "start_lr": self.start_lr,
            "target_lr": self.target_lr,
            "metric": self.metric,
            "direction": self.direction,
            "cooldown_steps": self.cooldown_steps,
            "window": self.window,
        })

        self.phase = PolicyPhase.PLATEAU_WATCH if self.warmup_steps == 0 else PolicyPhase.WARMUP
        self._anchored_target_lr: float | None = None
        self._best_value: float | None = None
        self._best_step: int = 0
        self._stall_steps: int = 0
        self._recover_entry_best: float | None = None
        self._recover_entry_step: int = 0
        self._phase_history: list[tuple[int, str]] = []
        self._recent_metrics: list[float] = []
        self._record_phase(0)

    @property
    def _effective_window(self) -> int:
        window = self.window if self.window is not None else self.plateau_patience + 1
        return max(2, int(window))

    def transition_phase(self, new_phase: PolicyPhase, *, step: int) -> None:
        """Transition the policy phase (raises if illegal)."""
        allowed = _PHASE_TRANSITIONS.get(self.phase, frozenset())
        if new_phase not in allowed:
            raise ValueError(
                f"Invalid policy phase transition: {self.phase.value} → {new_phase.value}. "
                f"Allowed: {[p.value for p in allowed]}"
            )
        self.phase = new_phase
        self._record_phase(step)
        if new_phase == PolicyPhase.RECOVER:
            self._recover_entry_best = self._best_value
            self._recover_entry_step = step
            self._stall_steps = 0
        elif new_phase == PolicyPhase.PLATEAU_WATCH:
            self._stall_steps = 0
        elif new_phase == PolicyPhase.AGGRESSIVE_REDUCE:
            self._stall_steps = 0

    def observe(self, state: TrainingState) -> None:
        if self._anchored_target_lr is None and self.target_lr is None:
            current = state.learning_rate
            if current is not None and current > 0:
                self._anchored_target_lr = float(current)

        if not state.metric_is_fresh(self.metric):
            self._maybe_transition_on_observe(state)
            self._publish_diagnostics(state)
            return

        value = state.metric(self.metric)
        if value is None or not isfinite(float(value)):
            self._maybe_transition_on_observe(state)
            self._publish_diagnostics(state)
            return
        value = float(value)
        self._recent_metrics.append(value)
        self._recent_metrics = self._recent_metrics[-self._effective_window :]

        if self._best_value is None or self._is_improvement(value, self._best_value):
            self._best_value = value
            self._best_step = state.step
            if self.phase == PolicyPhase.PLATEAU_WATCH:
                self._stall_steps = 0
        elif self.phase == PolicyPhase.PLATEAU_WATCH:
            self._stall_steps += 1

        self._maybe_transition_on_observe(state)
        self._publish_diagnostics(state)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        # Warmup acts every step; lifecycle cooldown must not block the ramp.
        if self.phase == PolicyPhase.WARMUP:
            if self._agent_state == AgentState.COOLDOWN:
                self._agent_state = AgentState.IDLE
            if self._agent_state == AgentState.IDLE:
                self._agent_state = AgentState.OBSERVING
            self._record_stateful_diagnostics(state)
        elif not self._ready_to_act(state):
            self._publish_diagnostics(state)
            return None

        self._maybe_transition_on_observe(state)
        decision = self._decide_for_phase(state)
        if decision is None:
            self._mark_no_action(state)
            self._publish_diagnostics(state)
            return None

        decision.payload.setdefault("policy_phase", self.phase.value)
        self._mark_deciding(state)
        self._publish_diagnostics(state)
        return decision

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        lr = max(self.min_lr, float(decision.payload["learning_rate"]))
        if self.max_lr is not None:
            lr = min(self.max_lr, lr)
        mutations.set_learning_rate(lr)

        phase_at_decision = str(decision.payload.get("policy_phase", self.phase.value))
        if phase_at_decision == PolicyPhase.WARMUP.value:
            saved = self.cooldown_steps
            self.cooldown_steps = 0
            self._mark_action_applied(mutations, decision.action)
            self.cooldown_steps = saved
        else:
            self._mark_action_applied(mutations, decision.action)
            if phase_at_decision == PolicyPhase.PLATEAU_WATCH.value:
                # Mild reduce bought more time — reset stall so we don't immediately escalate.
                self._stall_steps = 0

        # Only advance AGGRESSIVE_REDUCE → RECOVER after a successful apply so
        # governance blocks do not skip the reduce.
        if (
            phase_at_decision == PolicyPhase.AGGRESSIVE_REDUCE.value
            and self.phase == PolicyPhase.AGGRESSIVE_REDUCE
        ):
            self.transition_phase(PolicyPhase.RECOVER, step=mutations.state.step)

        self._publish_diagnostics(mutations)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "multi-phase LR policy: warmup → plateau_watch → aggressive_reduce → recover",
            "actions": ["adjust_learning_rate"],
            "phases": [p.value for p in PolicyPhase],
            "phase": self.phase.value,
            "warmup_steps": self.warmup_steps,
            "plateau_patience": self.plateau_patience,
            "recover_patience": self.recover_patience,
            "mild_factor": self.mild_factor,
            "aggressive_factor": self.aggressive_factor,
            "enable_mild_reduce": self.enable_mild_reduce,
            "metric": self.metric,
            "direction": self.direction,
            "min_lr": self.min_lr,
            **self._stateful_plan(),
        }

    def phase_status(self, step: int) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "warmup_steps": self.warmup_steps,
            "plateau_patience": self.plateau_patience,
            "recover_patience": self.recover_patience,
            "stall_steps": self._stall_steps,
            "best_value": self._best_value,
            "best_step": self._best_step,
            "recover_entry_step": self._recover_entry_step,
            "phase_history": list(self._phase_history[-8:]),
            **self.stateful_status(step),
        }

    def publish_shared(self, state: TrainingState) -> list[AgentSnapshot]:
        from ..orchestration.agent_shared import AgentLifecycleSharedPayload

        snapshots: list[AgentSnapshot] = []
        typed = StageMachineSharedPayload.from_phase_status(self.phase_status(state.step))
        payload = typed.to_dict() if typed is not None else {**self.phase_status(state.step), "schema_version": 1}
        snapshots.append(
            AgentSnapshot.from_payload(
                agent_name=self.name,
                topic=SharedTopic.STAGE_MACHINE,
                step=state.step,
                payload=payload,
            )
        )
        life = AgentLifecycleSharedPayload.from_mapping(self.stateful_status(state.step))
        if life is not None:
            snapshots.append(
                AgentSnapshot.from_payload(
                    agent_name=self.name,
                    topic=SharedTopic.AGENT_LIFECYCLE,
                    step=state.step,
                    payload=life.to_dict(),
                )
            )
        return snapshots

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _decide_for_phase(self, state: TrainingState) -> AgentDecision | None:
        if self.phase == PolicyPhase.WARMUP:
            return self._decide_warmup(state)
        if self.phase == PolicyPhase.PLATEAU_WATCH:
            return self._decide_plateau_watch(state)
        if self.phase == PolicyPhase.AGGRESSIVE_REDUCE:
            return self._decide_aggressive_reduce(state)
        if self.phase == PolicyPhase.RECOVER:
            return None
        return None

    def _decide_warmup(self, state: TrainingState) -> AgentDecision | None:
        if self.warmup_steps <= 0 or state.step <= 0 or state.step > self.warmup_steps:
            return None
        target = self._warmup_target_lr(state)
        if target is None:
            return None
        start = self.start_lr if self.start_lr is not None else target / float(max(self.warmup_steps, 1))
        progress = min(max(state.step, 1), self.warmup_steps) / float(self.warmup_steps)
        next_lr = start + (target - start) * progress
        next_lr = max(self.min_lr, next_lr)
        if self.max_lr is not None:
            next_lr = min(self.max_lr, next_lr)
        current = state.learning_rate
        if current is not None and abs(float(current) - next_lr) <= 1e-12:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"warmup step {state.step}/{self.warmup_steps} (phase={self.phase.value})",
            payload={"learning_rate": float(next_lr), "policy_phase": self.phase.value},
        )

    def _decide_plateau_watch(self, state: TrainingState) -> AgentDecision | None:
        if not self.enable_mild_reduce:
            return None
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        if self._stall_steps < self.plateau_patience:
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.mild_factor)
        if next_lr >= float(current_lr):
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"mild reduce after {self._stall_steps} stall steps "
                f"(phase={self.phase.value}, factor={self.mild_factor})"
            ),
            payload={"learning_rate": float(next_lr), "policy_phase": self.phase.value},
        )

    def _decide_aggressive_reduce(self, state: TrainingState) -> AgentDecision | None:
        current_lr = state.learning_rate
        if current_lr is None:
            return None
        if current_lr <= self.min_lr:
            # Nothing left to cut — skip straight to recover.
            self.transition_phase(PolicyPhase.RECOVER, step=state.step)
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.aggressive_factor)
        if next_lr >= float(current_lr):
            self.transition_phase(PolicyPhase.RECOVER, step=state.step)
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"aggressive reduce after plateau "
                f"(phase={self.phase.value}, factor={self.aggressive_factor})"
            ),
            payload={"learning_rate": float(next_lr), "policy_phase": self.phase.value},
        )

    def _maybe_transition_on_observe(self, state: TrainingState) -> None:
        if self.phase == PolicyPhase.WARMUP and state.step > self.warmup_steps:
            self.transition_phase(PolicyPhase.PLATEAU_WATCH, step=state.step)
            return

        if self.phase == PolicyPhase.PLATEAU_WATCH:
            # With mild reduce enabled, allow a longer stall window before escalating.
            escalate_after = self.plateau_patience * (2 if self.enable_mild_reduce else 1)
            if self._stall_steps >= escalate_after:
                self.transition_phase(PolicyPhase.AGGRESSIVE_REDUCE, step=state.step)
            return

        if self.phase == PolicyPhase.RECOVER:
            value = state.metric(self.metric)
            improved = (
                value is not None
                and self._recover_entry_best is not None
                and self._is_improvement(float(value), self._recover_entry_best)
            )
            if improved:
                self.transition_phase(PolicyPhase.PLATEAU_WATCH, step=state.step)
                return
            if state.step - self._recover_entry_step >= self.recover_patience:
                self.transition_phase(PolicyPhase.AGGRESSIVE_REDUCE, step=state.step)

    def _warmup_target_lr(self, state: TrainingState) -> float | None:
        if self.target_lr is not None:
            return float(self.target_lr)
        if self._anchored_target_lr is not None:
            return float(self._anchored_target_lr)
        current = state.learning_rate
        return float(current) if current is not None else None

    def _is_improvement(self, value: float, best: float) -> bool:
        if self.direction == "min":
            return value < best - self.min_delta
        return value > best + self.min_delta

    def _record_phase(self, step: int) -> None:
        self._phase_history.append((int(step), self.phase.value))
        if len(self._phase_history) > 64:
            self._phase_history = self._phase_history[-64:]

    def _publish_diagnostics(self, state: TrainingState | MutationProvider) -> None:
        if isinstance(state, TrainingState):
            state.diagnostics["stage_machine"] = self.phase_status(state.step)
        else:
            state.set_diagnostic("stage_machine", self.phase_status(state.state.step))

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "stateful": super().checkpoint_state(),
            "configuration": {
                "warmup_steps": self.warmup_steps,
                "plateau_patience": self.plateau_patience,
                "recover_patience": self.recover_patience,
                "mild_factor": self.mild_factor,
                "aggressive_factor": self.aggressive_factor,
                "enable_mild_reduce": self.enable_mild_reduce,
                "min_delta": self.min_delta,
                "min_lr": self.min_lr,
                "max_lr": self.max_lr,
                "start_lr": self.start_lr,
                "target_lr": self.target_lr,
                "metric": self.metric,
                "direction": self.direction,
                "window": self.window,
            },
            "policy_state": {
                "phase": self.phase.value,
                "anchored_target_lr": self._anchored_target_lr,
                "best_value": self._best_value,
                "best_step": self._best_step,
                "stall_steps": self._stall_steps,
                "recover_entry_best": self._recover_entry_best,
                "recover_entry_step": self._recover_entry_step,
                "phase_history": [[step, phase] for step, phase in self._phase_history],
                "recent_metrics": list(self._recent_metrics),
            },
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "stateful", "configuration", "policy_state"
        }:
            raise ValueError("StageMachineAgent checkpoint state has an invalid shape")
        if type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("Unsupported StageMachineAgent checkpoint state schema")
        super().validate_checkpoint_state(state["stateful"])

        configuration = state["configuration"]
        expected_configuration = {
            "warmup_steps", "plateau_patience", "recover_patience", "mild_factor", "aggressive_factor",
            "enable_mild_reduce", "min_delta", "min_lr", "max_lr", "start_lr", "target_lr", "metric",
            "direction", "window",
        }
        if not isinstance(configuration, dict) or set(configuration) != expected_configuration:
            raise ValueError("StageMachineAgent checkpoint configuration is invalid")
        for key in ("warmup_steps", "plateau_patience", "recover_patience"):
            value = configuration[key]
            if type(value) is not int or value < (0 if key == "warmup_steps" else 1):
                raise ValueError(f"StageMachineAgent checkpoint {key} is invalid")
        if type(configuration["enable_mild_reduce"]) is not bool:
            raise ValueError("StageMachineAgent checkpoint enable_mild_reduce must be boolean")
        for key in ("mild_factor", "aggressive_factor"):
            value = configuration[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"StageMachineAgent checkpoint {key} must be finite")
            if not 0 < float(value) < 1:
                raise ValueError(f"StageMachineAgent checkpoint {key} must be in (0, 1)")
        for key in ("min_delta", "min_lr", "max_lr", "start_lr", "target_lr"):
            value = configuration[key]
            if value is None and key in {"max_lr", "start_lr", "target_lr"}:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"StageMachineAgent checkpoint {key} must be finite")
        if float(configuration["min_lr"]) < 0:
            raise ValueError("StageMachineAgent checkpoint min_lr must be non-negative")
        if not isinstance(configuration["metric"], str) or not configuration["metric"]:
            raise ValueError("StageMachineAgent checkpoint metric must be a non-empty string")
        if not isinstance(configuration["direction"], str) or configuration["direction"] not in {"min", "max"}:
            raise ValueError("StageMachineAgent checkpoint direction is invalid")
        window = configuration["window"]
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("StageMachineAgent checkpoint window must be a positive integer or null")

        policy_state = state["policy_state"]
        expected_policy_state = {
            "phase", "anchored_target_lr", "best_value", "best_step", "stall_steps", "recover_entry_best",
            "recover_entry_step", "phase_history", "recent_metrics",
        }
        if not isinstance(policy_state, dict) or set(policy_state) != expected_policy_state:
            raise ValueError("StageMachineAgent policy checkpoint state is invalid")
        try:
            PolicyPhase(policy_state["phase"])
        except (TypeError, ValueError) as exc:
            raise ValueError("StageMachineAgent checkpoint phase is invalid") from exc
        for key in ("anchored_target_lr", "best_value", "recover_entry_best"):
            value = policy_state[key]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
            ):
                raise ValueError(f"StageMachineAgent checkpoint {key} must be finite or null")
        for key in ("best_step", "stall_steps", "recover_entry_step"):
            value = policy_state[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"StageMachineAgent checkpoint {key} must be a non-negative integer")
        history = policy_state["phase_history"]
        if not isinstance(history, list) or len(history) > 64:
            raise ValueError("StageMachineAgent checkpoint phase_history is invalid")
        for entry in history:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("StageMachineAgent checkpoint phase_history entry is invalid")
            if type(entry[0]) is not int or entry[0] < 0:
                raise ValueError("StageMachineAgent checkpoint phase_history step is invalid")
            try:
                PolicyPhase(entry[1])
            except (TypeError, ValueError) as exc:
                raise ValueError("StageMachineAgent checkpoint phase_history phase is invalid") from exc
        recent_metrics = policy_state["recent_metrics"]
        effective_window = max(
            2,
            int(window) if window is not None else int(configuration["plateau_patience"]) + 1,
        )
        if not isinstance(recent_metrics, list) or len(recent_metrics) > effective_window:
            raise ValueError("StageMachineAgent checkpoint recent_metrics is invalid")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
            for value in recent_metrics
        ):
            raise ValueError("StageMachineAgent checkpoint recent_metrics must contain finite numbers")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["stateful"])
        configuration = state["configuration"]
        for key, value in configuration.items():
            setattr(self, key, value)
        policy_state = state["policy_state"]
        self.phase = PolicyPhase(policy_state["phase"])
        self._anchored_target_lr = policy_state["anchored_target_lr"]
        self._best_value = policy_state["best_value"]
        self._best_step = policy_state["best_step"]
        self._stall_steps = policy_state["stall_steps"]
        self._recover_entry_best = policy_state["recover_entry_best"]
        self._recover_entry_step = policy_state["recover_entry_step"]
        self._phase_history = [(int(step), str(phase)) for step, phase in policy_state["phase_history"]]
        self._recent_metrics = [float(value) for value in policy_state["recent_metrics"]]


__all__ = ["PolicyPhase", "StageMachineAgent"]
