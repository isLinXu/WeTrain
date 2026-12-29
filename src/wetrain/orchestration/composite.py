"""CompositeAgent: declarative composition of multiple agents into one.

Instead of managing a flat list of agents manually, users can compose
them into a single :class:`CompositeAgent` that delegates ``observe``,
``decide``, and ``apply`` to its children in order.

Key features
------------
* **Sequential observation** – all children observe the same state.
* **First-decision wins** – the first child that returns a non-None
  decision becomes the composite's decision; remaining children are
  skipped for that step.
* **Transparent delegation** – ``apply`` delegates to the child that
  produced the winning decision.
* **Plan aggregation** – ``plan`` merges child plans into a composite
  overview.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any

from ..agents import AgentDecision, BaseAgent
from ..agents.base import _decide_with_goal, _observe_with_goal
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState


class CompositeAgent(BaseAgent):
    """Compose multiple agents into a single agent with first-decision-wins semantics.

    Parameters
    ----------
    children : list[BaseAgent]
        Ordered list of child agents.  Earlier children have higher
        implicit priority.
    name : str, optional
        Override the composite agent name.  Defaults to
        ``"composite(<child_names>)"``.
    """

    name = "composite-agent"

    def __init__(
        self,
        children: list[BaseAgent],
        *,
        name: str | None = None,
    ) -> None:
        if not children:
            raise ValueError("CompositeAgent requires at least one child agent.")
        self._children = tuple(children)
        if name is not None:
            self.name = name

    @property
    def children(self) -> tuple[BaseAgent, ...]:
        """Fixed topology: pending commands retain their original child indices."""
        return self._children

    @property
    def child_names(self) -> list[str]:
        return [child.name for child in self.children]

    def observe(self, state: TrainingState) -> None:
        for child in self.children:
            child.observe(state)

    def observe_with_goal(self, state: TrainingState, goal: Goal) -> None:
        for child in self.children:
            _observe_with_goal(child, state, goal)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        for idx, child in enumerate(self.children):
            decision = child.decide(graph, state)
            if decision is not None:
                return AgentDecision(
                    action=decision.action,
                    reason=f"[composite:{child.name}] {decision.reason}",
                    payload=deepcopy(decision.payload),
                    execution_path=(idx, *decision.execution_path),
                )
        return None

    def decide_with_goal(self, graph: Graph, state: TrainingState, goal: Goal) -> AgentDecision | None:
        for idx, child in enumerate(self.children):
            decision = _decide_with_goal(child, graph, state, goal)
            if decision is not None:
                return AgentDecision(
                    action=decision.action,
                    reason=f"[composite:{child.name}] {decision.reason}",
                    payload=deepcopy(decision.payload),
                    execution_path=(idx, *decision.execution_path),
                )
        return None

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        if not decision.execution_path:
            raise ValueError("CompositeAgent requires a decision with an execution_path")
        index, *remaining = decision.execution_path
        if type(index) is not int or not 0 <= index < len(self.children):
            raise ValueError("CompositeAgent decision has an invalid child index")
        child = self.children[index]
        if remaining and not isinstance(child, (CompositeAgent, ChainedAgent)):
            raise ValueError("CompositeAgent decision path extends beyond its child")
        prefix = f"[composite:{child.name}] "
        child_decision = AgentDecision(
            action=decision.action,
            reason=decision.reason.removeprefix(prefix),
            payload=deepcopy(decision.payload),
            execution_path=tuple(remaining),
        )
        child.apply(graph, mutations, child_decision)

    def plan(self, goal: Goal) -> dict[str, Any]:
        child_plans = [child.plan(goal) for child in self.children]
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "composite first-decision-wins",
            "children": child_plans,
            "child_names": self.child_names,
        }


class ChainedAgent(BaseAgent):
    """Chain multiple agents so that *all* decisions are collected and applied.

    Unlike :class:`CompositeAgent` (first-decision-wins), ChainedAgent
    snapshots decisions from every child; the orchestrator governs and applies
    each leaf independently in order. A rejection does not undo earlier success;
    a newly terminal state cancels the remaining leaves. Opaque batches cannot
    be passed directly to ``apply``. This
    is useful when children operate on disjoint resources (e.g. one adjusts
    LR while another freezes modules).

    Parameters
    ----------
    children : list[BaseAgent]
        Ordered list of child agents.
    name : str, optional
        Override the chained agent name.
    """

    name = "chained-agent"

    def __init__(
        self,
        children: list[BaseAgent],
        *,
        name: str | None = None,
    ) -> None:
        if not children:
            raise ValueError("ChainedAgent requires at least one child agent.")
        self._children = tuple(children)
        if name is not None:
            self.name = name

    @property
    def children(self) -> tuple[BaseAgent, ...]:
        return self._children

    @property
    def child_names(self) -> list[str]:
        return [child.name for child in self.children]

    def observe(self, state: TrainingState) -> None:
        for child in self.children:
            child.observe(state)

    def observe_with_goal(self, state: TrainingState, goal: Goal) -> None:
        for child in self.children:
            _observe_with_goal(child, state, goal)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        decisions = []
        for idx, child in enumerate(self.children):
            decision = child.decide(graph, state)
            if decision is not None:
                decisions.append(AgentDecision(
                    action=decision.action,
                    reason=f"[chained:{child.name}] {decision.reason}",
                    payload=deepcopy(decision.payload),
                    execution_path=(idx, *decision.execution_path),
                ))

        if not decisions:
            return None

        reasons = " | ".join(decision.reason for decision in decisions)
        return AgentDecision(
            action="chained",
            reason=reasons,
            payload={"child_count": len(decisions), "decisions": [asdict(item) for item in decisions]},
        )

    def decide_with_goal(self, graph: Graph, state: TrainingState, goal: Goal) -> AgentDecision | None:
        decisions = []
        for idx, child in enumerate(self.children):
            decision = _decide_with_goal(child, graph, state, goal)
            if decision is not None:
                decisions.append(AgentDecision(
                    action=decision.action,
                    reason=f"[chained:{child.name}] {decision.reason}",
                    payload=deepcopy(decision.payload),
                    execution_path=(idx, *decision.execution_path),
                ))

        if not decisions:
            return None

        reasons = " | ".join(decision.reason for decision in decisions)
        return AgentDecision(
            action="chained",
            reason=reasons,
            payload={"child_count": len(decisions), "decisions": [asdict(item) for item in decisions]},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        # Batch application belongs to the orchestrator, which reviews each leaf.
        # A caller may only apply an already expanded, routed leaf here.
        child, child_decision = _route_child(self, decision)
        child.apply(graph, mutations, child_decision)

    def plan(self, goal: Goal) -> dict[str, Any]:
        child_plans = [child.plan(goal) for child in self.children]
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "chained all-decisions-applied",
            "children": child_plans,
            "child_names": self.child_names,
        }


def _route_child(agent: CompositeAgent | ChainedAgent, decision: AgentDecision) -> tuple[BaseAgent, AgentDecision]:
    if not decision.execution_path:
        raise ValueError("Composed decisions must be expanded and governed before apply")
    index, *remaining = decision.execution_path
    if type(index) is not int or not 0 <= index < len(agent.children):
        raise ValueError("Composed decision has an invalid child index")
    child = agent.children[index]
    kind = "composite" if isinstance(agent, CompositeAgent) else "chained"
    return child, AgentDecision(
        decision.action,
        decision.reason.removeprefix(f"[{kind}:{child.name}] "),
        deepcopy(decision.payload),
        tuple(remaining),
    )


def _expand_agent_decision(agent: Any, decision: AgentDecision) -> list[AgentDecision]:
    """Resolve a snapshot into independently governed leaves, preserving root paths."""
    if not isinstance(decision, AgentDecision):
        raise TypeError("decision must be an AgentDecision")
    decision.validate()
    if not isinstance(agent, (CompositeAgent, ChainedAgent)):
        if getattr(decision, "execution_path", ()):
            raise ValueError("Decision path extends beyond its leaf agent")
        return [decision]
    if decision.execution_path:
        child, child_decision = _route_child(agent, decision)
        kind = "composite" if isinstance(agent, CompositeAgent) else "chained"
        return [AgentDecision(
            leaf.action, f"[{kind}:{child.name}] {leaf.reason}", deepcopy(leaf.payload),
            (decision.execution_path[0], *leaf.execution_path),
        ) for leaf in _expand_agent_decision(child, child_decision)]
    if not isinstance(agent, ChainedAgent) or decision.action != "chained":
        raise ValueError("Composed decision is missing its execution_path")
    records = decision.payload.get("decisions")
    count = decision.payload.get("child_count")
    if not isinstance(records, list) or not records or type(count) is not int or count != len(records):
        raise ValueError("Chained decision requires a complete child decision snapshot")
    leaves = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid chained child decision")
        child_command = AgentDecision(**deepcopy(record))
        if not child_command.execution_path:
            raise ValueError("Chained child decision is missing its execution_path")
        leaves.extend(_expand_agent_decision(agent, child_command))
    return leaves
