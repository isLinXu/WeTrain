"""Agent base classes and decision types."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState


@dataclass(slots=True)
class AgentDecision:
    action: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    # Stable child indices through nested composites; part of the reviewed command.
    execution_path: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate the mutable decision again at a control-plane boundary."""
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("AgentDecision.action must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("AgentDecision.reason must be a non-empty string")
        if isinstance(self.payload, dict):
            pass
        elif isinstance(self.payload, Mapping):
            self.payload = dict(self.payload)
        else:
            raise TypeError("AgentDecision.payload must be a mapping")
        if not isinstance(self.execution_path, (tuple, list)):
            raise ValueError("execution_path must be a tuple or list of non-negative integer child indices")
        self.execution_path = tuple(self.execution_path)
        if any(type(index) is not int or index < 0 for index in self.execution_path):
            raise ValueError("execution_path must contain non-negative integer child indices")


class BaseAgent:
    """Base interface for agents that supervise training."""

    name = "base-agent"

    def observe(self, state: TrainingState) -> None:
        """Consume the latest state before a decision."""

    def observe_with_goal(self, state: TrainingState, goal: Goal) -> None:
        """Observe a step with its active objective available to the agent.

        Existing agents keep their ``observe(state)`` contract. Agents that
        need the objective can override this method without reaching into the
        runtime or shared graph for goal configuration.
        """
        self.observe(state)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        return None

    def decide_with_goal(self, graph: Graph, state: TrainingState, goal: Goal) -> AgentDecision | None:
        """Decide with the active objective while preserving legacy agents."""
        return self.decide(graph, state)

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        raise NotImplementedError

    def reflect(self, outcome: Any) -> None:
        """Receive feedback after an applied decision's observation window.

        The default hook preserves existing agents.  Attaching an
        ``AgentPolicyAdapter`` adds learning without requiring every agent to
        implement its own feedback loop.
        """

        adapter = getattr(self, "_policy_adapter", None)
        if adapter is not None:
            adapter.record_outcome(outcome)

    def receive_memory_suggestions(self, suggestions: list[dict[str, Any]]) -> None:
        """Receive ranked historical evidence before deciding (optional hook)."""

        self._memory_suggestions = list(suggestions)

    def publish_shared(self, state: TrainingState) -> list[Any] | None:
        """Optionally publish read-only :class:`~wetrain.agent_shared.AgentSnapshot` values.

        Called by the orchestrator after ``observe`` and before peer ``decide``.
        Return ``None`` or an empty list when this agent has nothing to share.
        """

        return None

    def receive_shared_state(self, shared: Any) -> None:
        """Receive a read-only :class:`~wetrain.agent_shared.AgentSharedState` view.

        Called after all agents have observed/published for the current step.
        """

        self._shared_state = shared

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {"agent": self.name, "goal_metric": goal.primary_metric, "strategy": "observe-and-act"}

    def checkpoint_config(self) -> dict[str, Any] | None:
        """Return static decision configuration for strict resume matching.

        Agents whose constructor configuration affects future decisions should
        expose that configuration as JSON-native values. Agents that serialize
        and restore their complete configuration in ``checkpoint_state`` may
        leave this unset.
        """
        configuration = getattr(self, "_checkpoint_configuration", None)
        adapter = getattr(self, "_policy_adapter", None)
        if configuration is None and adapter is None:
            return None
        result: dict[str, Any] = {}
        if configuration is not None:
            result["agent"] = deepcopy(configuration)
        if adapter is not None:
            result["policy_adapter"] = adapter.checkpoint_config()
        return result

    def _set_checkpoint_config(self, configuration: dict[str, Any]) -> None:
        """Register constructor options as a stable resume fingerprint."""

        def normalize(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [normalize(item) for item in value]
            return deepcopy(value)

        self._checkpoint_configuration = normalize(configuration)

    def checkpoint_state(self) -> dict[str, Any] | None:
        """Return resumable agent state, or ``None`` when the agent is stateless.

        Custom agents with mutable decision state should override this together
        with :meth:`validate_checkpoint_state` and :meth:`load_checkpoint_state`.
        Returned state must contain only JSON-native values.
        """
        adapter = getattr(self, "_policy_adapter", None)
        return adapter.checkpoint_state() if adapter is not None else None

    def validate_checkpoint_state(self, state: Any) -> None:
        """Validate saved state without mutating this agent."""
        adapter = getattr(self, "_policy_adapter", None)
        if adapter is None:
            if state is not None:
                raise ValueError(f"{self.__class__.__name__} does not support checkpoint state")
        elif state is None:
            raise ValueError("Resume failed: checkpoint is missing attached AgentPolicyAdapter state")
        else:
            adapter.validate_checkpoint_state(state)

    def load_checkpoint_state(self, state: Any) -> None:
        """Restore state after it has passed :meth:`validate_checkpoint_state`."""
        BaseAgent.validate_checkpoint_state(self, state)
        adapter = getattr(self, "_policy_adapter", None)
        if adapter is not None:
            adapter.load_checkpoint_state(state)


def _observe_with_goal(agent: Any, state: TrainingState, goal: Goal | None) -> None:
    contextual = getattr(agent, "observe_with_goal", None)
    if goal is not None and callable(contextual):
        contextual(state, deepcopy(goal))
    else:
        agent.observe(state)


def _decide_with_goal(agent: Any, graph: Graph, state: TrainingState, goal: Goal | None) -> Any:
    contextual = getattr(agent, "decide_with_goal", None)
    if goal is not None and callable(contextual):
        return contextual(graph, state, deepcopy(goal))
    return agent.decide(graph, state)


class AgentState(str, Enum):
    """Lifecycle state for agents with persistent multi-step behavior."""

    IDLE = "idle"
    OBSERVING = "observing"
    ACTING = "acting"
    COOLDOWN = "cooldown"


# Valid state transitions for the agent FSM.
_AGENT_STATE_TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.IDLE: frozenset({AgentState.OBSERVING}),
    AgentState.OBSERVING: frozenset({AgentState.ACTING, AgentState.IDLE}),
    AgentState.ACTING: frozenset({AgentState.COOLDOWN, AgentState.IDLE}),
    AgentState.COOLDOWN: frozenset({AgentState.IDLE, AgentState.OBSERVING}),
}


class StatefulAgent(BaseAgent):
    """Base for agents that can act repeatedly with an optional cooldown.

    The agent follows a finite state machine:

        IDLE → OBSERVING → ACTING → COOLDOWN → IDLE → ...

    - **IDLE**: No action pending, waiting for next observation cycle.
    - **OBSERVING**: Agent is evaluating the current state to decide whether to act.
    - **ACTING**: Agent has decided to act; decision will be applied.
    - **COOLDOWN**: Agent has just acted and is waiting before it can act again.

    The ``_ready_to_act()`` method transitions IDLE → OBSERVING and returns True
    if the agent is allowed to make a decision. If the agent is in COOLDOWN, it
    stays there until the cooldown period expires, then transitions to IDLE.

    The ``_mark_action_applied()`` method transitions to COOLDOWN (if cooldown_steps > 0)
    or back to IDLE (if no cooldown needed).
    """

    def __init__(self, *, cooldown_steps: int = 0) -> None:
        self.cooldown_steps = max(0, int(cooldown_steps))
        self._set_checkpoint_config({"cooldown_steps": self.cooldown_steps})
        self._agent_state = AgentState.IDLE
        self._last_action_step: int | None = None
        self._last_action: str | None = None
        self._action_count = 0

    @property
    def agent_state(self) -> AgentState:
        return self._agent_state

    @property
    def last_action_step(self) -> int | None:
        return self._last_action_step

    @property
    def action_count(self) -> int:
        return self._action_count

    def transition_to(self, new_state: AgentState) -> None:
        """Attempt a state transition. Raises ValueError if the transition is invalid."""
        allowed = _AGENT_STATE_TRANSITIONS.get(self._agent_state, frozenset())
        if new_state not in allowed:
            raise ValueError(
                f"Invalid state transition: {self._agent_state.value} → {new_state.value}. "
                f"Allowed transitions: {[s.value for s in allowed]}"
            )
        self._agent_state = new_state

    def _ready_to_act(self, state: TrainingState) -> bool:
        if self._in_cooldown(state.step):
            self._agent_state = AgentState.COOLDOWN
            self._record_stateful_diagnostics(state)
            return False
        # Transition from current state to OBSERVING
        if self._agent_state == AgentState.COOLDOWN:
            self._agent_state = AgentState.IDLE
        if self._agent_state == AgentState.IDLE:
            self._agent_state = AgentState.OBSERVING
        self._record_stateful_diagnostics(state)
        return True

    def _mark_deciding(self, state: TrainingState) -> None:
        """Mark that the agent is in the ACTING state (decision made, pending apply)."""
        if self._agent_state == AgentState.OBSERVING:
            self._agent_state = AgentState.ACTING
        self._record_stateful_diagnostics(state)

    def _mark_action_applied(self, state: TrainingState | MutationProvider, action: str) -> None:
        publish = getattr(state, "set_agent_lifecycle", None)
        local_state = cast(TrainingState, state if isinstance(state, TrainingState) else state.state)
        step = local_state.step
        self._last_action_step = step
        self._last_action = action
        self._action_count += 1
        self._agent_state = AgentState.COOLDOWN if self.cooldown_steps > 0 else AgentState.IDLE
        if callable(publish):
            publish(self.stateful_status(step))
        else:
            self._record_stateful_diagnostics(local_state)

    def _mark_no_action(self, state: TrainingState) -> None:
        """Mark that the agent observed but decided not to act (OBSERVING → IDLE)."""
        if self._agent_state == AgentState.OBSERVING:
            self._agent_state = AgentState.IDLE
        self._record_stateful_diagnostics(state)

    def _record_stateful_diagnostics(self, state: TrainingState) -> None:
        agent_states = dict(state.diagnostics.get("agent_states", {}))
        agent_states[self.name] = self.stateful_status(state.step)
        state.diagnostics["agent_states"] = agent_states

    def stateful_status(self, step: int) -> dict[str, Any]:
        return {
            "state": self._agent_state.value,
            "cooldown_steps": self.cooldown_steps,
            "cooldown_remaining": self._cooldown_remaining(step),
            "last_action": self._last_action,
            "last_action_step": self._last_action_step,
            "action_count": self._action_count,
        }

    def publish_shared(self, state: TrainingState) -> list[Any] | None:
        """Publish lifecycle status on :attr:`~wetrain.agent_shared.SharedTopic.AGENT_LIFECYCLE`."""
        from ..orchestration.agent_shared import AgentLifecycleSharedPayload, AgentSnapshot, SharedTopic

        status = self.stateful_status(state.step)
        typed = AgentLifecycleSharedPayload.from_mapping(status)
        if typed is None:
            return None
        return [
            AgentSnapshot.from_payload(
                agent_name=self.name,
                topic=SharedTopic.AGENT_LIFECYCLE,
                step=state.step,
                payload=typed.to_dict(),
            )
        ]

    def _stateful_plan(self) -> dict[str, Any]:
        return {
            "cooldown_steps": self.cooldown_steps,
            "state": self._agent_state.value,
            "action_count": self._action_count,
        }

    def _in_cooldown(self, step: int) -> bool:
        return self._cooldown_remaining(step) > 0

    def _cooldown_remaining(self, step: int) -> int:
        if self._last_action_step is None or self.cooldown_steps <= 0:
            return 0
        elapsed = step - self._last_action_step
        if elapsed < 0:
            elapsed = 0
        return max(0, self.cooldown_steps - elapsed)

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": BaseAgent.checkpoint_state(self),
            "lifecycle": {
                "state": self._agent_state.value,
                "cooldown_steps": self.cooldown_steps,
                "last_action_step": self._last_action_step,
                "last_action": self._last_action,
                "action_count": self._action_count,
            },
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or type(state.get("schema_version")) is not int:
            raise ValueError("StatefulAgent checkpoint state must be a versioned dictionary")
        if state["schema_version"] != 1:
            raise ValueError("Unsupported StatefulAgent checkpoint state schema")
        if set(state) != {"schema_version", "base_state", "lifecycle"}:
            raise ValueError("StatefulAgent checkpoint state has an invalid shape")
        BaseAgent.validate_checkpoint_state(self, state["base_state"])
        lifecycle = state.get("lifecycle")
        expected = {"state", "cooldown_steps", "last_action_step", "last_action", "action_count"}
        if not isinstance(lifecycle, dict) or set(lifecycle) != expected:
            raise ValueError("StatefulAgent lifecycle checkpoint state is invalid")
        try:
            AgentState(lifecycle["state"])
        except (TypeError, ValueError) as exc:
            raise ValueError("StatefulAgent checkpoint lifecycle state is invalid") from exc
        for key in ("cooldown_steps", "action_count"):
            value = lifecycle[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"StatefulAgent checkpoint {key} must be a non-negative integer")
        last_action_step = lifecycle["last_action_step"]
        if last_action_step is not None and (type(last_action_step) is not int or last_action_step < 0):
            raise ValueError("StatefulAgent checkpoint last_action_step must be a non-negative integer or null")
        last_action = lifecycle["last_action"]
        if last_action is not None and (not isinstance(last_action, str) or not last_action):
            raise ValueError("StatefulAgent checkpoint last_action must be a non-empty string or null")
        if (last_action_step is None) != (last_action is None):
            raise ValueError("StatefulAgent checkpoint last action and step must be set together")

    def load_checkpoint_state(self, state: Any) -> None:
        StatefulAgent.validate_checkpoint_state(self, state)
        BaseAgent.load_checkpoint_state(self, state["base_state"])
        lifecycle = state["lifecycle"]
        self._agent_state = AgentState(lifecycle["state"])
        self.cooldown_steps = lifecycle["cooldown_steps"]
        self._last_action_step = lifecycle["last_action_step"]
        self._last_action = lifecycle["last_action"]
        self._action_count = lifecycle["action_count"]

    def _any_module_parameter_seen(self, module_names: list[str], parameter_names: Iterable[str]) -> bool:
        seen = list(parameter_names)
        return any(self._matches_module_parameter(module, name) for module in module_names for name in seen)

    def _all_module_parameters_seen(self, module_names: list[str], parameter_names: Iterable[str]) -> bool:
        if not module_names:
            return False
        seen = list(parameter_names)
        return all(any(self._matches_module_parameter(module, name) for name in seen) for module in module_names)

    def _matches_module_parameter(self, module_name: str, parameter_name: str) -> bool:
        if module_name == "":
            return bool(parameter_name)
        return parameter_name == module_name or parameter_name.startswith(f"{module_name}.")
