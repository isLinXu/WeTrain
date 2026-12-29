from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..agents import BaseAgent
from ..agents.base import _decide_with_goal, _observe_with_goal
from ..core.events import EventLog
from ..core.goal import Goal
from ..core.graph import Graph, GraphNode
from ..core.state import TrainingState
from ..core.state_layers import create_layer
from ..orchestration.composite import _expand_agent_decision
from ..orchestration.planner import AgentPlanner
from ._sandbox_clone import CloneFactories, SandboxCloneError, StateCloner
from .policy import (
    InterventionPolicy,
    InterventionTracker,
    intervention_rule_requirement,
)
from .supervisor import HumanSupervisor, review_request_to_dict

__all__ = ["AgentSandbox", "SandboxAction", "SandboxCloneError", "SandboxResult"]


@dataclass(slots=True)
class SandboxAction:
    step: int
    agent: str
    action: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    allowed: bool = True
    blocked_by: str | None = None
    blocked_reason: str | None = None
    execution_path: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SandboxResult:
    actions: list[SandboxAction]
    events: EventLog
    final_state: TrainingState
    graph_snapshot: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [action.to_dict() for action in self.actions],
            "events": [
                {
                    "kind": event.kind,
                    "message": event.message,
                    "step": event.step,
                    "payload": dict(event.payload),
                }
                for event in self.events.events
            ],
            "final_state": self.final_state.to_dict(),
            "graph": self.graph_snapshot,
        }


class AgentSandbox:
    """Preview decisions on independent policy/state sessions, without apply().

    Opaque resources require explicit clone_factories. Trusted Python code is
    shared; globals, class state, I/O and custom factory side effects are not
    contained by this in-process preview.
    """

    def __init__(
        self,
        *,
        graph: Graph,
        goal: Goal,
        agents: list[BaseAgent],
        supervisor: HumanSupervisor | None = None,
        intervention_policy: InterventionPolicy | None = None,
        clone_factories: CloneFactories | None = None,
    ) -> None:
        self.graph = graph
        self.goal = goal
        self.agents = agents
        self.supervisor = supervisor
        self.intervention_policy = intervention_policy
        self.clone_factories = clone_factories
        self.tracker = InterventionTracker()

    def run(self, states: list[TrainingState | dict[str, Any]]) -> SandboxResult:
        self.tracker = InterventionTracker()
        graph, goal, agents, supervisor, policy, copied_states = StateCloner(self.clone_factories).isolated(
            (self.graph, self.goal, self.agents, self.supervisor, self.intervention_policy, states)
        )
        if not isinstance(graph, Graph) or not isinstance(goal, Goal):
            raise SandboxCloneError('Sandbox factories must preserve Graph and Goal interfaces')
        if supervisor is not None and not isinstance(supervisor, HumanSupervisor):
            raise SandboxCloneError('Sandbox supervisor factory must return a HumanSupervisor')
        if policy is not None and not isinstance(policy, InterventionPolicy):
            raise SandboxCloneError('Sandbox policy factory must return an InterventionPolicy')
        session = AgentSandbox(graph=graph, goal=goal, agents=agents, supervisor=supervisor,
                               intervention_policy=policy, clone_factories=self.clone_factories)
        plan = AgentPlanner().build(agents, goal, graph, supervisor=supervisor)
        graph.add_node(GraphNode(name='agent_plan', kind='agent_plan', config=plan.to_dict()))
        result = session._run_isolated(copied_states)
        self.tracker = session.tracker
        return result

    def _run_isolated(self, states: list[TrainingState | dict[str, Any]]) -> SandboxResult:
        event_log = EventLog()
        actions: list[SandboxAction] = []
        final_state = TrainingState(status="initialized")
        event_log.emit("sandbox", "sandbox started", step=0)
        for index, item in enumerate(states, start=1):
            state = self._state_from(item, default_step=index)
            final_state = state
            event_log.emit("sandbox_step", "sandbox observed state", step=state.step, state=state.to_dict())
            for agent in self.agents:
                _observe_with_goal(agent, state, self.goal)
                decision = _decide_with_goal(agent, self.graph, state, self.goal)
                if decision is None:
                    continue
                for leaf in _expand_agent_decision(agent, decision):
                    sandbox_action = SandboxAction(
                        step=state.step,
                        agent=agent.name,
                        action=leaf.action,
                        reason=leaf.reason,
                        payload=StateCloner(self.clone_factories).isolated(leaf.payload),
                        execution_path=tuple(leaf.execution_path),
                    )
                    requirement = intervention_rule_requirement(leaf.action, self.intervention_policy)
                    if requirement is not None:
                        sandbox_action.allowed = False
                        sandbox_action.blocked_by = "intervention_policy"
                        sandbox_action.blocked_reason = requirement
                    if sandbox_action.allowed and self.intervention_policy is not None:
                        intervention_review = self.intervention_policy.review(leaf, state, self.tracker)
                        if not intervention_review.allowed:
                            sandbox_action.allowed = False
                            sandbox_action.blocked_by = "intervention_policy"
                            sandbox_action.blocked_reason = intervention_review.reason
                    if self.supervisor is not None and sandbox_action.allowed:
                        review_for_agent = getattr(self.supervisor, "review_for_agent", None)
                        if callable(review_for_agent):
                            approved, review = review_for_agent(
                                agent.name, leaf, agent, step=state.step
                            )
                        else:
                            approved, review = self.supervisor.review(agent.name, leaf, step=state.step)
                        event_log.emit(
                            "sandbox_review",
                            f"supervisor reviewed {agent.name}:{leaf.action}",
                            step=state.step,
                            approved=approved,
                            request=review_request_to_dict(review),
                        )
                        if not approved:
                            sandbox_action.allowed = False
                            sandbox_action.blocked_by = "supervisor"
                            sandbox_action.blocked_reason = "supervisor rejected action"
                    if sandbox_action.allowed:
                        self.tracker.record(leaf.action, state.step)
                        event_log.emit(
                            "sandbox_action",
                            f"{agent.name} would execute {leaf.action}",
                            step=state.step,
                            reason=leaf.reason,
                            payload=dict(leaf.payload),
                        )
                    else:
                        event_log.emit(
                            "sandbox_blocked",
                            f"sandbox blocked {agent.name}:{leaf.action}",
                            step=state.step,
                            blocked_by=sandbox_action.blocked_by,
                            reason=sandbox_action.blocked_reason,
                            payload=dict(leaf.payload),
                        )
                    actions.append(sandbox_action)
        event_log.emit("sandbox", "sandbox finished", step=final_state.step, action_count=len(actions))
        return SandboxResult(
            actions=actions,
            events=event_log,
            final_state=final_state,
            graph_snapshot=self.graph.snapshot(),
        )

    def _state_from(self, item: TrainingState | dict[str, Any], *, default_step: int) -> TrainingState:
        if isinstance(item, TrainingState):
            return item
        state = TrainingState(
            step=int(item.get("step", default_step)),
            epoch=int(item.get("epoch", 0)),
            status=str(item.get("status", "running")),
            metrics=create_layer("metrics", dict(item.get("metrics", {}))),
            optimization=create_layer("optimization", dict(item.get("optimization", {}))),
            representation=create_layer("representation", dict(item.get("representation", {}))),
            runtime=create_layer("runtime", dict(item.get("runtime", {}))),
            data=create_layer("data", dict(item.get("data", {}))),
            learning_rate=item.get("learning_rate"),
            best_metric=item.get("best_metric"),
            goal_progress=item.get("goal_progress"),
            diagnostics=create_layer("diagnostics", dict(item.get("diagnostics", {}))),
        )
        return state
