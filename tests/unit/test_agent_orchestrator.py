from __future__ import annotations

import threading
from typing import Any

import pytest

from wetrain import (
    AgentDecision,
    AgentOrchestrator,
    AgentRuntimeServices,
    CoordinationResolution,
    CoordinationStrategy,
    DeferLowPriorityStrategy,
    EventLog,
    Goal,
    Graph,
    GraphNode,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
    MergeSameActionStrategy,
    MutationHandler,
    RollbackGuard,
    RuntimeAgentCoordinator,
    RuntimeConflict,
)
from wetrain.core.state import TrainingState
from wetrain.orchestration.async_agent import AsyncAgentConfig, AsyncAgentOutcome
from wetrain.torch.distributed_decision import BroadcastDecision


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def services(runtime_graph: Graph | None = None) -> AgentRuntimeServices:
    runtime_graph = runtime_graph or graph()
    state = TrainingState(step=1, status="running", metrics={"loss": 1.0}, learning_rate=0.1)
    mutation_handler = MutationHandler(runtime_graph, state)
    return AgentRuntimeServices(
        graph=runtime_graph,
        state=state,
        goal=Goal(primary_metric="loss", direction="min"),
        event_log=EventLog(),
        mutations=mutation_handler,
        rollback_guard=RollbackGuard(),
        learning_rate=mutation_handler.learning_rate,
    )


def _configured_orchestrator(*args: Any, **kwargs: Any) -> AgentOrchestrator:
    kwargs.setdefault("intervention_policy", InterventionPolicy.learning_rate(max_calls=100))
    return AgentOrchestrator(*args, **kwargs)


def test_apply_agent_decision_uses_mutation_provider_boundary() -> None:
    class LRAgent:
        name = "lr-agent"

        def apply(self, graph, mutations, decision):
            assert not hasattr(mutations, "save_checkpoint")
            mutations.set_learning_rate(decision.payload["learning_rate"])
            mutations.set_diagnostic("provider_seen", True)

    runtime_services = services()
    orchestrator = _configured_orchestrator()
    decision = AgentDecision(
        action="adjust_learning_rate",
        reason="unit test",
        payload={"learning_rate": 0.02},
    )

    orchestrator.apply_agent_decision(LRAgent(), decision, runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.02
    assert runtime_services.state.learning_rate == 0.02
    assert runtime_services.state.query("provider_seen") is True
    assert runtime_services.state.query("intervention_counts") == {"adjust_learning_rate": 1}
    assert "lr-agent executed adjust_learning_rate" in "\n".join(runtime_services.event_log.timeline())


def test_agent_decision_callbacks_receive_isolated_state_and_goal_snapshots() -> None:
    class MutatingAgent:
        name = "mutating-agent"

        def observe_with_goal(self, state, goal):
            state.status = "stopped_by_operator"
            state.step = 999
            state.diagnostics["should_stop"] = True
            goal.max_steps = 1

        def decide_with_goal(self, graph, state, goal):
            state.status = "stopped_by_operator"
            state.goal_progress = 1.0
            state.diagnostics["should_stop"] = True
            goal.max_steps = 1
            return None

        def publish_shared(self, state):
            state.status = "stopped_by_operator"
            state.diagnostics["should_stop"] = True
            return []

    runtime_services = services()
    agent = MutatingAgent()
    orchestrator = _configured_orchestrator()

    assert orchestrator.decide_agent(agent, runtime_services) is None
    orchestrator._collect_agent_snapshots(agent, runtime_services)

    assert runtime_services.state.status == "running"
    assert runtime_services.state.step == 1
    assert runtime_services.goal.max_steps == 100
    assert not runtime_services.state.diagnostics.get("should_stop")


def test_lr_apply_cannot_mutate_runtime_status_through_state_snapshot() -> None:
    class MutatingLRAgent:
        name = "mutating-lr-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])
            mutations.state.status = "max_steps_reached"
            mutations.state.step = 999
            mutations.state.diagnostics["early_stopped"] = True

    runtime_services = services()
    orchestrator = _configured_orchestrator()

    assert orchestrator.apply_agent_decision(
        MutatingLRAgent(),
        AgentDecision("adjust_learning_rate", "lower rate", {"learning_rate": 0.02}),
        runtime_services,
    )

    assert runtime_services.state.status == "running"
    assert runtime_services.state.step == 1
    assert not runtime_services.state.diagnostics.get("early_stopped")
    assert runtime_services.state.learning_rate == 0.02


def test_lr_apply_cannot_call_stop_mutation_and_compensates() -> None:
    class MutatingLRAgent:
        name = "mutating-lr-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])
            mutations.request_stop("unauthorized", status="max_steps_reached")

    runtime_services = services()
    orchestrator = _configured_orchestrator()

    assert not orchestrator.apply_agent_decision(
        MutatingLRAgent(),
        AgentDecision("adjust_learning_rate", "lower rate", {"learning_rate": 0.02}),
        runtime_services,
    )

    assert runtime_services.state.status == "running"
    assert runtime_services.state.learning_rate == 0.1
    assert not runtime_services.state.diagnostics.get("early_stopped")


def test_handle_agents_coordinated_records_conflict_and_applies_winner() -> None:
    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason=f"{self.name} wants lr",
                payload={"learning_rate": self.learning_rate},
            )

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    runtime_services = services()
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())

    orchestrator.handle_agents_coordinated(
        [LRAgent("first-lr-agent", 0.05), LRAgent("second-lr-agent", 0.01)],
        runtime_services,
    )

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.05
    assert runtime_services.state.query("runtime_coordination")["conflict_count"] == 1
    assert len(orchestrator.blackboard.conflicts) == 1
    timeline = "\n".join(runtime_services.event_log.timeline())
    assert "agent_conflict" in timeline
    assert "agent_conflict_blocked" in timeline


@pytest.mark.parametrize(
    ("mode", "switch_priority", "expected_review"),
    [
        ("sync", 0.8, True),
        ("sync", 0.6, False),
        ("async", 0.8, True),
        ("distributed", 0.8, True),
    ],
)
def test_unapproved_optimizer_switch_cannot_block_auto_approved_lr(
    mode: str, switch_priority: float, expected_review: bool,
) -> None:
    class SwitchAgent:
        name = "switch-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("switch_optimizer", "replace optimizer", {"optimizer_name": "adam"})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.switch_optimizer("adam", learning_rate=0.05)

    class LRAgent:
        name = "lr-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "lower learning rate", {"learning_rate": 0.02})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    switch_agent, lr_agent = SwitchAgent(), LRAgent()
    runtime_services = services()
    supervisor = HumanSupervisor()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(
            action_priorities={"switch_optimizer": switch_priority, "adjust_learning_rate": 0.7},
        ),
        intervention_policy=InterventionPolicy(rules={
            "switch_optimizer": InterventionRule(max_calls=4),
            "adjust_learning_rate": InterventionRule(max_calls=100),
        }),
        supervisor=supervisor,
    )

    if mode == "sync":
        orchestrator.handle_agents_coordinated([switch_agent, lr_agent], runtime_services)
    elif mode == "async":
        class Worker:
            def __init__(self) -> None:
                self._locks = {}

            def lock_for(self, agent):
                return self._locks.setdefault(id(agent), threading.RLock())

        outcomes = [
            AsyncAgentOutcome(
                agent=agent,
                agent_name=agent.name,
                observed_step=runtime_services.state.step,
                latency_seconds=0.01,
                decision=agent.decide(runtime_services.graph, runtime_services.state),
                timeline_id=runtime_services.state.timeline_id,
            )
            for agent in (switch_agent, lr_agent)
        ]
        orchestrator.handle_async_outcomes(outcomes, Worker(), runtime_services)
    else:
        class Transport:
            def is_active(self) -> bool:
                return True

            def is_primary(self) -> bool:
                return True

            def broadcast_decisions(self, decisions):
                return list(decisions or [])

            def barrier(self) -> None:
                return None

        runtime_services.decision_transport = Transport()
        orchestrator.handle_agents_coordinated([switch_agent, lr_agent], runtime_services)

    assert switch_agent.applied == 0
    assert lr_agent.applied == 1
    assert runtime_services.state.learning_rate == pytest.approx(0.02)
    assert runtime_services.graph.get("optimizer").config.get("name") != "adam"
    assert [request.action for request in supervisor.pending_reviews.values()] == (
        ["switch_optimizer"] if expected_review else []
    )
    blocked = [event for event in runtime_services.event_log.events if event.kind == "agent_approval_blocked"]
    assert len(blocked) == 1
    assert blocked[0].payload["action"] == "switch_optimizer"
    fallbacks = [event for event in runtime_services.event_log.events if event.kind == "agent_approval_fallback"]
    assert len(fallbacks) == int(expected_review)
    if expected_review:
        review_id = fallbacks[0].payload["pending_review"]["review_id"]
        assert review_id == "rev-0001"
        assert review_id in supervisor.pending_reviews
        assert [intent["action"] for intent in fallbacks[0].payload["selected"]] == ["adjust_learning_rate"]
        assert [intent["agent"] for intent in fallbacks[0].payload["selected"]] == ["lr-agent"]
    assert orchestrator.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_pending_sibling_review_does_not_block_auto_approved_lr() -> None:
    class SchedulerAgent:
        name = "scheduler-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("set_scheduler_gamma", "change scheduler", {"gamma": 0.8})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            pytest.fail("a scheduler action awaiting review must not be applied")

    class LRAgent:
        name = "lr-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "lower learning rate", {"learning_rate": 0.02})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    scheduler_agent, lr_agent = SchedulerAgent(), LRAgent()
    runtime_services = services()
    supervisor = HumanSupervisor()
    orchestrator = _configured_orchestrator(
        supervisor=supervisor,
        intervention_policy=InterventionPolicy(rules={
            "adjust_learning_rate": InterventionRule(max_calls=10),
            "adjust_scheduler_gamma": InterventionRule(max_calls=10),
        }),
    )

    orchestrator.handle_agents_coordinated([scheduler_agent, lr_agent], runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.02)
    assert scheduler_agent.applied == 0
    assert lr_agent.applied == 1
    assert [request.action for request in supervisor.pending_reviews.values()] == ["set_scheduler_gamma"]
    assert not [event for event in runtime_services.event_log.events if event.kind == "agent_approval_fallback"]


def test_only_winning_pending_same_resource_proposal_creates_review() -> None:
    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(
                "adjust_learning_rate", f"proposal from {self.name}", {"learning_rate": self.learning_rate}
            )

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    first, second = LRAgent("first-lr-agent", 0.03), LRAgent("second-lr-agent", 0.01)
    runtime_services = services()
    supervisor = HumanSupervisor(auto_approve=set())
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(),
        supervisor=supervisor,
    )

    orchestrator.handle_agents_coordinated([first, second], runtime_services)

    requests = list(supervisor.pending_reviews.values())
    assert len(requests) == 1
    assert requests[0].agent_name == "first-lr-agent"
    assert requests[0].payload == {"learning_rate": 0.03}
    assert runtime_services.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.1)
    assert first.applied == second.applied == 0
    blocked = [event for event in runtime_services.event_log.events if event.kind == "agent_approval_blocked"]
    assert [event.payload["agent"] for event in blocked] == ["first-lr-agent", "second-lr-agent"]
    assert not [event for event in runtime_services.event_log.events if event.kind == "agent_approval_fallback"]


def test_custom_hierarchical_strategy_review_falls_back_to_approved_control() -> None:
    class LowestPriorityStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            winner = min(intents, key=lambda intent: intent.priority)
            blocked = [intent for intent in intents if intent is not winner]
            conflicts = (
                [RuntimeConflict(step=winner.step, resource=resource, selected=winner, blocked=blocked)]
                if blocked
                else []
            )
            return CoordinationResolution(selected=[winner], conflicts=conflicts)

    class SwitchAgent:
        name = "switch-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("switch_optimizer", "replace optimizer", {"optimizer_name": "adam"})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            pytest.fail("the optimizer switch must wait for review")

    class LRAgent:
        name = "lr-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "lower learning rate", {"learning_rate": 0.02})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    switch_agent, lr_agent = SwitchAgent(), LRAgent()
    runtime_services = services()
    supervisor = HumanSupervisor()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(
            strategy=LowestPriorityStrategy(),
            action_priorities={"switch_optimizer": 0.6, "adjust_learning_rate": 0.7},
        ),
        intervention_policy=InterventionPolicy(rules={
            "switch_optimizer": InterventionRule(max_calls=4),
            "adjust_learning_rate": InterventionRule(max_calls=10),
        }),
        supervisor=supervisor,
    )

    orchestrator.handle_agents_coordinated([switch_agent, lr_agent], runtime_services)

    request = next(iter(supervisor.pending_reviews.values()))
    fallback = next(event for event in runtime_services.event_log.events if event.kind == "agent_approval_fallback")
    assert request.action == "switch_optimizer"
    assert switch_agent.applied == 0
    assert lr_agent.applied == 1
    assert runtime_services.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.02)
    assert fallback.payload["pending_review"]["review_id"] == request.id
    assert fallback.payload["resource"] == "optimizer"
    assert [intent["action"] for intent in fallback.payload["selected"]] == ["adjust_learning_rate"]


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {"learning_rate": True},
        {"learning_rate": "0.01"},
        {"learning_rate": float("nan")},
        {"learning_rate": float("inf")},
    ],
)
def test_invalid_lr_proposal_is_isolated_from_valid_conflicting_agents(invalid_payload) -> None:
    class LRAgent:
        def __init__(self, name: str, payload: dict[str, Any]) -> None:
            self.name = name
            self.payload = payload

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", f"{self.name} proposal", dict(self.payload))

        def apply(self, graph, mutations, decision):
            if self.name == "invalid-lr-agent":
                raise AssertionError("Invalid LR proposals must be discarded before apply")
            mutations.set_learning_rate(decision.payload["learning_rate"])

    runtime_services = services()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()),
    )

    orchestrator.handle_agents_coordinated(
        [
            LRAgent("invalid-lr-agent", invalid_payload),
            LRAgent("valid-lr-agent", {"learning_rate": 0.04}),
        ],
        runtime_services,
    )

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.04)
    assert runtime_services.state.diagnostics["agent_errors"][0]["phase"] == "coordinate"
    assert runtime_services.state.diagnostics["runtime_coordination"]["intent_count"] == 1
    actions = [event for event in runtime_services.event_log.events if event.kind == "agent_action"]
    assert len(actions) == 1
    assert actions[0].message == "valid-lr-agent executed adjust_learning_rate"


def test_human_review_for_merged_lr_identifies_all_contributing_agents() -> None:
    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", f"proposal from {self.name}", {"learning_rate": self.learning_rate})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    first = LRAgent("first-lr-agent", 0.02)
    second = LRAgent("second-lr-agent", 0.04)
    runtime_services = services()
    supervisor = HumanSupervisor(auto_approve=set())
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()),
        supervisor=supervisor,
    )

    orchestrator.handle_agents_coordinated([first, second], runtime_services)

    request = next(iter(supervisor.pending_reviews.values()))
    assert request.agent_name == "first-lr-agent"
    assert request.contributing_agents == ("first-lr-agent", "second-lr-agent")
    assert request.payload == {"learning_rate": 0.03}
    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.1

    approved = orchestrator.apply_agent_decision(
        first,
        AgentDecision(request.action, request.reason, dict(request.payload)),
        runtime_services,
        approved_by_human=True,
        observed_step=request.observed_step,
        observed_timeline_id=request.timeline_id,
        contributing_agents=request.contributing_agents,
    )

    assert approved
    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.03
    applied_event = next(event for event in runtime_services.event_log.events if event.kind == "agent_action")
    assert applied_event.payload["contributing_agents"] == ["first-lr-agent", "second-lr-agent"]


def test_defer_strategy_applies_only_one_same_resource_write_per_step() -> None:
    from wetrain import InterventionPolicy

    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(
                "adjust_learning_rate",
                f"{self.name} proposal",
                {"learning_rate": self.learning_rate},
            )

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    first = LRAgent("first", 0.05)
    second = LRAgent("second", 0.01)
    runtime_services = services()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.7)),
        intervention_policy=InterventionPolicy.learning_rate(max_calls=2),
    )

    orchestrator.handle_agents_coordinated([first, second], runtime_services)

    assert first.applied == 1
    assert second.applied == 0
    assert runtime_services.state.learning_rate == 0.05
    assert orchestrator.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert runtime_services.state.diagnostics["runtime_coordination"]["deferred_count"] == 1


def test_optimizer_replacement_conflicts_with_child_lr_control() -> None:
    from wetrain import InterventionPolicy, InterventionRule, NumericLimit

    class SwitchAgent:
        name = "switch-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("switch_optimizer", "replace optimizer", {"optimizer_name": "adam"})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.switch_optimizer("adam", learning_rate=0.05)

    class LRAgent:
        name = "lr-agent"

        def __init__(self) -> None:
            self.applied = 0

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "change LR", {"learning_rate": 0.01})

        def apply(self, graph, mutations, decision):
            self.applied += 1
            mutations.set_learning_rate(decision.payload["learning_rate"])

    switch_agent = SwitchAgent()
    lr_agent = LRAgent()
    runtime_services = services()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(
            action_priorities={"switch_optimizer": 0.8, "adjust_learning_rate": 0.7}
        ),
        intervention_policy=InterventionPolicy(
            rules={
                "switch_optimizer": InterventionRule(max_calls=2),
                "adjust_learning_rate": InterventionRule(
                    max_calls=2,
                    numeric_limits={"learning_rate": NumericLimit(min_value=0.001, max_value=0.1)},
                ),
            }
        ),
    )

    orchestrator.handle_agents_coordinated([lr_agent, switch_agent], runtime_services)

    assert switch_agent.applied == 1
    assert lr_agent.applied == 0
    assert runtime_services.graph.get("optimizer").config["name"] == "adam"
    assert runtime_services.state.learning_rate == 0.05
    assert orchestrator.intervention_tracker.counts == {
        "switch_optimizer": 1,
        "adjust_learning_rate": 1,
    }


def test_merge_strategy_applies_only_one_action_for_a_shared_resource() -> None:
    class ActionAgent:
        def __init__(self, name: str, action: str, payload: dict[str, Any]) -> None:
            self.name = name
            self.action = action
            self.payload = payload
            self.applied: list[str] = []

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(self.action, f"{self.name} proposal", self.payload)

        def apply(self, graph, mutations, decision):
            self.applied.append(decision.action)
            if decision.action == "adjust_learning_rate":
                mutations.set_learning_rate(decision.payload["learning_rate"])

    lr_agent = ActionAgent("lr-agent", "adjust_learning_rate", {"learning_rate": 0.05})
    freeze_agent = ActionAgent("freeze-agent", "freeze_modules", {"modules": ["encoder"]})
    runtime_services = services()
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(
            strategy=MergeSameActionStrategy(),
            resource_by_action={"freeze_modules": "optimizer.learning_rate"},
        )
    )

    orchestrator.handle_agents_coordinated([lr_agent, freeze_agent], runtime_services)

    assert lr_agent.applied == ["adjust_learning_rate"]
    assert freeze_agent.applied == []
    assert runtime_services.state.learning_rate == 0.05
    conflicts = [event for event in runtime_services.event_log.events if event.kind == "agent_conflict"]
    assert len(conflicts) == 1
    assert [intent["action"] for intent in conflicts[0].payload["blocked"]] == ["freeze_modules"]


def test_orchestrator_isolates_decide_and_apply_errors() -> None:
    class BrokenDecideAgent:
        name = "broken-decide-agent"

        def observe(self, state):
            return None

        def decide(self, graph, state):
            raise RuntimeError("decision boom")

    class BrokenApplyAgent:
        name = "broken-apply-agent"

        def apply(self, graph, mutations, decision):
            raise RuntimeError("apply boom")

    runtime_services = services()
    orchestrator = _configured_orchestrator()

    assert orchestrator.decide_agent(BrokenDecideAgent(), runtime_services) is None
    orchestrator.apply_agent_decision(
        BrokenApplyAgent(),
        AgentDecision(action="adjust_learning_rate", reason="test", payload={"learning_rate": 0.02}),
        runtime_services,
    )

    errors = runtime_services.state.query("agent_errors")
    assert [error["phase"] for error in errors] == ["decide", "apply"]
    assert "agent_error" in "\n".join(runtime_services.event_log.timeline())


def test_async_outcomes_are_coordinated_before_apply() -> None:
    class Worker:
        def __init__(self, outcomes):
            self._outcomes = list(outcomes)
            self._locks = {}

        def drain(self):
            outcomes = self._outcomes
            self._outcomes = []
            return outcomes

        def lock_for(self, agent):
            return self._locks.setdefault(id(agent), threading.RLock())

    class LRAgent:
        def __init__(self, name: str) -> None:
            self.name = name

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    first_agent = LRAgent("first-lr-agent")
    second_agent = LRAgent("second-lr-agent")
    first_decision = AgentDecision(
        action="adjust_learning_rate",
        reason="first async lr",
        payload={"learning_rate": 0.05},
    )
    second_decision = AgentDecision(
        action="adjust_learning_rate",
        reason="second async lr",
        payload={"learning_rate": 0.01},
    )
    runtime_services = services()
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())
    worker = Worker(
        [
            AsyncAgentOutcome(
                agent=first_agent,
                agent_name=first_agent.name,
                observed_step=1,
                latency_seconds=0.01,
                decision=first_decision,
                timeline_id=runtime_services.state.timeline_id,
            ),
            AsyncAgentOutcome(
                agent=second_agent,
                agent_name=second_agent.name,
                observed_step=1,
                latency_seconds=0.01,
                decision=second_decision,
                timeline_id=runtime_services.state.timeline_id,
            ),
        ]
    )

    orchestrator.drain_async_agent_worker(worker, runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.05
    assert runtime_services.state.query("runtime_coordination")["conflict_count"] == 1
    assert len(orchestrator.blackboard.conflicts) == 1
    timeline = "\n".join(runtime_services.event_log.timeline())
    assert "agent_conflict" in timeline
    assert timeline.count("agent_async_decision") == 1


class _SingleOutcomeWorker:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self._locks = {}

    def drain(self):
        outcomes = self._outcomes
        self._outcomes = []
        return outcomes

    def lock_for(self, agent):
        return self._locks.setdefault(id(agent), threading.RLock())


class _RecordingLRAgent:
    def __init__(self, name: str) -> None:
        self.name = name

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


def test_async_chain_executes_old_snapshot_after_new_decide() -> None:
    from wetrain import EarlyStoppingAgent, InterventionPolicy, WarmupLRAgent
    from wetrain.orchestration.composite import ChainedAgent

    runtime = services()
    chain = ChainedAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.05), EarlyStoppingAgent(patience=1)])
    chain.observe(runtime.state)
    old = chain.decide(runtime.graph, runtime.state)
    runtime.state.step = 2
    chain.observe(runtime.state)
    chain.decide(runtime.graph, runtime.state)
    worker = _SingleOutcomeWorker([AsyncAgentOutcome(
        agent=chain, agent_name=chain.name, observed_step=1, latency_seconds=0.01, decision=old,
        timeline_id=runtime.state.timeline_id,
    )])
    orchestrator = _configured_orchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=1))
    orchestrator.drain_async_agent_worker(worker, runtime)
    assert runtime.state.status == "running"
    assert runtime.state.learning_rate == 0.05
    assert orchestrator.intervention_tracker.counts == {"adjust_learning_rate": 1}


def _outcome_at(agent, observed_step: int, *, timeline_id: str) -> AsyncAgentOutcome:
    return AsyncAgentOutcome(
        agent=agent,
        agent_name=agent.name,
        observed_step=observed_step,
        latency_seconds=0.01,
        timeline_id=timeline_id,
        decision=AgentDecision(
            action="adjust_learning_rate",
            reason="stale-test",
            payload={"learning_rate": 0.05},
        ),
    )


def test_stale_async_outcome_is_dropped_when_budget_exceeded() -> None:
    agent = _RecordingLRAgent("stale-lr-agent")
    runtime_services = services()
    runtime_services.state.step = 50
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(),
        async_config=AsyncAgentConfig(max_staleness=5),
    )
    worker = _SingleOutcomeWorker([_outcome_at(agent, observed_step=5, timeline_id=runtime_services.state.timeline_id)])

    orchestrator.drain_async_agent_worker(worker, runtime_services)

    # Decision was never applied; LR stays at its initial value.
    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.1
    assert runtime_services.state.query("stale_decisions") == 1
    timeline = "\n".join(runtime_services.event_log.timeline())
    assert "agent_decision_stale" in timeline
    assert "agent_async_decision" not in timeline


def test_fresh_async_outcome_within_budget_is_applied() -> None:
    agent = _RecordingLRAgent("fresh-lr-agent")
    runtime_services = services()
    runtime_services.state.step = 50
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(),
        async_config=AsyncAgentConfig(max_staleness=5),
    )
    worker = _SingleOutcomeWorker([_outcome_at(agent, observed_step=48, timeline_id=runtime_services.state.timeline_id)])

    orchestrator.drain_async_agent_worker(worker, runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.05
    assert runtime_services.state.diagnostics.get("stale_decisions") is None


def test_async_outcome_applied_when_staleness_disabled() -> None:
    agent = _RecordingLRAgent("default-lr-agent")
    runtime_services = services()
    runtime_services.state.step = 1000
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())
    worker = _SingleOutcomeWorker([_outcome_at(agent, observed_step=1, timeline_id=runtime_services.state.timeline_id)])

    orchestrator.drain_async_agent_worker(worker, runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.05
    assert runtime_services.state.diagnostics.get("stale_decisions") is None


class _FakeTransport:
    def __init__(self, *, primary: bool, deliver=None) -> None:
        self._primary = primary
        self._deliver = list(deliver or [])
        self.broadcast_payload = None
        self.barrier_calls = 0

    def is_active(self) -> bool:
        return True

    def is_primary(self) -> bool:
        return self._primary

    def broadcast_decisions(self, decisions):
        if self._primary:
            self.broadcast_payload = list(decisions or [])
            return self.broadcast_payload
        return list(self._deliver)

    def barrier(self) -> None:
        self.barrier_calls += 1


def _services_with_transport(transport) -> AgentRuntimeServices:
    runtime_services = services()
    runtime_services.decision_transport = transport
    return runtime_services


@pytest.mark.parametrize("failure", [False, True])
def test_chained_broadcast_contains_only_successful_children(failure) -> None:
    import json

    from wetrain import BaseAgent, InterventionPolicy, WarmupLRAgent
    from wetrain.orchestration.composite import ChainedAgent

    class FailingLR(BaseAgent):
        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "failing child", {"learning_rate": 0.01})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(0.01)
            raise RuntimeError("failure after reversible write")

    def chain():
        second = FailingLR() if failure else WarmupLRAgent(warmup_steps=1, target_lr=0.01)
        return ChainedAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.03), second])

    primary = _FakeTransport(primary=True)
    primary_services = _services_with_transport(primary)
    primary_orchestrator = _configured_orchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=2 if failure else 1))
    primary_orchestrator.handle_agents_coordinated([chain()], primary_services)
    packets = [BroadcastDecision(**json.loads(json.dumps(item.to_dict()))) for item in primary.broadcast_payload]
    assert len(packets) == 1
    assert packets[0].action == "adjust_learning_rate"
    assert packets[0].execution_path == [0]
    replica = _FakeTransport(primary=False, deliver=packets)
    replica_services = _services_with_transport(replica)
    _configured_orchestrator().handle_agents_coordinated([chain()], replica_services)
    for runtime in (primary_services, replica_services):
        assert runtime.graph.get("optimizer").config["learning_rate"] == 0.03
        assert runtime.state.diagnostics["intervention_counts"] == {"adjust_learning_rate": 1}


def test_nested_composite_broadcast_reaches_replica_without_local_decide() -> None:
    import json

    from wetrain import InterventionPolicy, WarmupLRAgent
    from wetrain.orchestration.composite import CompositeAgent

    def composite():
        return CompositeAgent([CompositeAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.03)])])

    primary = _FakeTransport(primary=True)
    primary_services = _services_with_transport(primary)
    primary_orchestrator = _configured_orchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=1))
    primary_orchestrator.handle_agents_coordinated([composite()], primary_services)
    packets = [BroadcastDecision(**json.loads(json.dumps(item.to_dict()))) for item in primary.broadcast_payload]
    assert packets[0].execution_path == [0, 0]

    replica = _FakeTransport(primary=False, deliver=packets)
    replica_services = _services_with_transport(replica)
    replica_orchestrator = _configured_orchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=1))
    replica_orchestrator.handle_agents_coordinated([composite()], replica_services)
    for runtime in (primary_services, replica_services):
        assert runtime.graph.get("optimizer").config["learning_rate"] == 0.03
        assert runtime.state.diagnostics["intervention_counts"] == {"adjust_learning_rate": 1}
    assert primary.barrier_calls == replica.barrier_calls == 1


def test_primary_rank_applies_locally_and_broadcasts_approved_decisions() -> None:
    class LRAgent:
        name = "lr-agent"

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason="primary decision",
                payload={"learning_rate": 0.03},
            )

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    transport = _FakeTransport(primary=True)
    runtime_services = _services_with_transport(transport)
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())

    orchestrator.handle_agents_coordinated([LRAgent()], runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.03
    assert transport.broadcast_payload is not None
    assert len(transport.broadcast_payload) == 1
    broadcast = transport.broadcast_payload[0]
    assert broadcast.action == "adjust_learning_rate"
    assert broadcast.agent_index == 0
    assert broadcast.payload["learning_rate"] == 0.03
    assert broadcast.contributing_agents == ("lr-agent",)
    assert transport.barrier_calls == 1


def test_merged_lr_broadcast_preserves_contributors_on_replica() -> None:
    import json

    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "merge probe", {"learning_rate": self.learning_rate})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    primary_agents = [LRAgent("lr-a", 0.02), LRAgent("lr-b", 0.04)]
    primary = _FakeTransport(primary=True)
    primary_services = _services_with_transport(primary)
    orchestrator = _configured_orchestrator(
        coordinator=RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()),
    )

    orchestrator.handle_agents_coordinated(primary_agents, primary_services)

    packet = BroadcastDecision(**json.loads(json.dumps(primary.broadcast_payload[0].to_dict())))
    assert packet.contributing_agents == ("lr-a", "lr-b")
    replica = _FakeTransport(primary=False, deliver=[packet])
    replica_services = _services_with_transport(replica)
    _configured_orchestrator().handle_agents_coordinated(
        [LRAgent("lr-a", 0.02), LRAgent("lr-b", 0.04)],
        replica_services,
    )

    assert replica_services.graph.get("optimizer").config["learning_rate"] == 0.03
    applied_event = next(event for event in replica_services.event_log.events if event.kind == "agent_action")
    assert applied_event.payload["contributing_agents"] == ["lr-a", "lr-b"]


def test_replica_rank_applies_broadcast_decision_and_ignores_local_decide() -> None:
    class DivergentAgent:
        name = "lr-agent"

        def observe(self, state):
            return None

        def decide(self, graph, state):
            # A replica must not act on its own (potentially different) decision.
            return AgentDecision(
                action="adjust_learning_rate",
                reason="local replica decision",
                payload={"learning_rate": 0.99},
            )

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    transport = _FakeTransport(
        primary=False,
        deliver=[
            BroadcastDecision(
                agent_index=0,
                action="adjust_learning_rate",
                reason="primary decision",
                payload={"learning_rate": 0.03},
            )
        ],
    )
    runtime_services = _services_with_transport(transport)
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())

    orchestrator.handle_agents_coordinated([DivergentAgent()], runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.03
    assert runtime_services.state.diagnostics["intervention_counts"]["adjust_learning_rate"] == 1
    assert transport.barrier_calls == 1
    timeline = "\n".join(runtime_services.event_log.timeline())
    assert "agent_decision_replicated" in timeline


def test_replica_skips_out_of_range_agent_index() -> None:
    class Agent:
        name = "lr-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    transport = _FakeTransport(
        primary=False,
        deliver=[
            BroadcastDecision(
                agent_index=5,
                action="adjust_learning_rate",
                reason="stale index",
                payload={"learning_rate": 0.03},
            )
        ],
    )
    runtime_services = _services_with_transport(transport)
    orchestrator = _configured_orchestrator(coordinator=RuntimeAgentCoordinator())

    orchestrator.handle_agents_coordinated([Agent()], runtime_services)

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.1
    assert transport.barrier_calls == 1


@pytest.mark.parametrize(
    "policy",
    [None, InterventionPolicy(rules={"stop_training": InterventionRule(max_calls=1)})],
)
def test_lr_mutation_fails_closed_without_explicit_intervention_rule(policy) -> None:
    class LRAgent:
        name = "unconfigured-lr-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    runtime_services = services()
    supervisor = HumanSupervisor(auto_approve={"adjust_learning_rate"})
    orchestrator = AgentOrchestrator(intervention_policy=policy, supervisor=supervisor)

    assert not orchestrator.apply_agent_decision(
        LRAgent(),
        AgentDecision("adjust_learning_rate", "missing rule", {"learning_rate": 0.02}),
        runtime_services,
    )

    assert runtime_services.graph.get("optimizer").config["learning_rate"] == 0.1
    assert not supervisor.pending_reviews
    assert runtime_services.state.diagnostics["intervention_blocked_reason"]
    assert any(event.kind == "intervention_blocked" for event in runtime_services.event_log.events)
