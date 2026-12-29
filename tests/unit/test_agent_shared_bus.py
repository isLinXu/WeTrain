from __future__ import annotations

from types import MappingProxyType

import pytest

from wetrain import (
    SHARED_SCHEMA_VERSION,
    AgentOrchestrator,
    AgentRuntimeServices,
    AgentSnapshot,
    EventLog,
    Goal,
    Graph,
    GraphNode,
    PolicyPhase,
    SharedAgentBus,
    SharedPhaseAwareLRAgent,
    SharedTopic,
    StageMachineAgent,
    StageMachineSharedPayload,
    TrainingState,
    read_stage_machine,
    validate_shared_payload,
)
from wetrain.governance.rollback_guard import RollbackGuard


class FakeMutations:
    def __init__(self, state: TrainingState) -> None:
        self.state = state
        self.graph = Graph()
        self.event_log = EventLog()
        self.goal = Goal(primary_metric="loss", direction="min", max_steps=100)
        self.report = None
        self.learning_rates: list[float] = []

    def learning_rate(self) -> float | None:
        return self.state.learning_rate

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(float(value))
        self.state.learning_rate = float(value)
        self.state.optimization["learning_rate"] = float(value)


def _services(state: TrainingState, shared=None) -> AgentRuntimeServices:
    mutations = FakeMutations(state)
    return AgentRuntimeServices(
        graph=Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})),
        state=state,
        goal=Goal(primary_metric="loss", direction="min", max_steps=100),
        event_log=EventLog(),
        mutations=mutations,
        rollback_guard=RollbackGuard(policy=None, pending=[]),
        learning_rate=mutations.learning_rate,
        shared=shared,
    )


def test_shared_bus_publish_get_and_readonly() -> None:
    bus = SharedAgentBus()
    bus.begin_step(3)
    snap = AgentSnapshot.from_payload(
        agent_name="stage-machine-agent",
        topic=SharedTopic.STAGE_MACHINE,
        step=3,
        payload={"phase": "warmup", "stall_steps": 0},
    )
    assert snap.payload["schema_version"] == SHARED_SCHEMA_VERSION
    assert bus.publish(snap) is True
    assert bus.get(SharedTopic.STAGE_MACHINE) is not None
    assert bus.get(SharedTopic.STAGE_MACHINE).payload["phase"] == "warmup"
    view = bus.as_readonly()
    assert view.get(SharedTopic.STAGE_MACHINE).payload["phase"] == "warmup"
    assert not hasattr(view, "publish")
    assert isinstance(view.view(), MappingProxyType)
    meta = bus.meta()
    assert meta["schema_version"] == SHARED_SCHEMA_VERSION
    assert meta["snapshot_count"] == 1
    assert meta["rejected_count"] == 0


def test_known_topic_validation_soft_and_strict() -> None:
    soft = SharedAgentBus(strict=False)
    soft.begin_step(1)
    bad = AgentSnapshot(
        agent_name="x",
        topic=SharedTopic.STAGE_MACHINE,
        step=1,
        payload=MappingProxyType({"stall_steps": 1}),  # missing phase
    )
    assert soft.publish(bad) is False
    assert soft.get(SharedTopic.STAGE_MACHINE) is None
    assert soft.meta()["rejected_count"] == 1

    strict = SharedAgentBus(strict=True)
    strict.begin_step(1)
    with pytest.raises(ValueError, match="rejected"):
        strict.publish(bad)


def test_agent_snapshot_from_payload_rejects_invalid_known_topic() -> None:
    with pytest.raises(ValueError, match="stage_machine"):
        AgentSnapshot.from_payload(
            agent_name="x",
            topic=SharedTopic.STAGE_MACHINE,
            step=1,
            payload={"nope": True},
        )
    freeform = AgentSnapshot.from_payload(
        agent_name="x",
        topic="custom.metrics",
        step=1,
        payload={"ok": 1},
    )
    assert freeform.topic == "custom.metrics"


def test_stage_machine_payload_roundtrip() -> None:
    typed = StageMachineSharedPayload.from_mapping(
        {
            "phase": "plateau_watch",
            "stall_steps": 2,
            "phase_history": [[0, "warmup"], [3, "plateau_watch"]],
            "best_value": 1.25,
        }
    )
    assert typed is not None
    assert typed.phase == "plateau_watch"
    assert typed.stall_steps == 2
    assert typed.phase_history[0] == (0, "warmup")
    again = StageMachineSharedPayload.from_mapping(typed.to_dict())
    assert again == typed
    assert validate_shared_payload(SharedTopic.STAGE_MACHINE, typed.to_dict()) is None


def test_read_stage_machine_helper() -> None:
    bus = SharedAgentBus()
    bus.begin_step(2)
    bus.publish(
        AgentSnapshot.from_payload(
            agent_name="stage-machine-agent",
            topic=SharedTopic.STAGE_MACHINE,
            step=2,
            payload={"phase": "recover", "stall_steps": 0},
        )
    )
    typed = read_stage_machine(bus.as_readonly())
    assert typed is not None
    assert typed.phase == "recover"

    state = TrainingState(step=2, status="running", metrics={"loss": 1.0})
    state.diagnostics[SharedTopic.STAGE_MACHINE] = {"phase": "warmup", "stall_steps": 0}
    assert read_stage_machine(state=state).phase == "warmup"


def test_orchestrator_two_pass_exposes_phase_before_peer_decide() -> None:
    stage = StageMachineAgent(
        warmup_steps=0,
        plateau_patience=2,
        cooldown_steps=0,
        min_delta=0.0,
    )
    consumer = SharedPhaseAwareLRAgent(
        allowed_phases=("plateau_watch",),
        reduce_factor=0.5,
        min_stall_steps=1,
    )
    orch = AgentOrchestrator()
    state = TrainingState(step=1, status="running", metrics={"loss": 1.0}, learning_rate=0.1)
    services = _services(state)

    orch.handle_agents_coordinated([stage, consumer], services)
    assert SharedTopic.STAGE_MACHINE in state.diagnostics["agent_shared"]
    assert SharedTopic.AGENT_LIFECYCLE in state.diagnostics["agent_shared"]
    assert state.diagnostics["agent_shared_meta"]["schema_version"] == SHARED_SCHEMA_VERSION
    assert consumer._shared is not None
    typed = read_stage_machine(consumer._shared)
    assert typed is not None
    assert typed.phase == "plateau_watch"

    state.step = 2
    state.metrics["loss"] = 1.0
    services = _services(state)
    orch.observe_agent(stage, services)
    orch.observe_agent(consumer, services)
    orch._publish_shared_pass([stage, consumer], services)
    assert services.shared is not None
    typed = read_stage_machine(services.shared)
    assert typed is not None
    assert typed.stall_steps >= 1
    consumer.receive_shared_state(services.shared)
    decision = consumer.decide(services.graph, state)
    assert decision is not None
    assert decision.payload["shared_phase"] == "plateau_watch"
    assert decision.payload["learning_rate"] == 0.05
    assert decision.payload["shared_schema_version"] == SHARED_SCHEMA_VERSION


def test_shared_phase_aware_skips_warmup() -> None:
    stage = StageMachineAgent(warmup_steps=5, plateau_patience=3, target_lr=0.1, start_lr=0.01, cooldown_steps=0)
    consumer = SharedPhaseAwareLRAgent(allowed_phases=("plateau_watch",), min_stall_steps=0)
    assert stage.phase is PolicyPhase.WARMUP

    state = TrainingState(step=1, status="running", metrics={"loss": 1.0}, learning_rate=0.1)
    services = _services(state)
    orch = AgentOrchestrator()
    orch.observe_agent(stage, services)
    orch._publish_shared_pass([stage], services)
    consumer.receive_shared_state(services.shared)
    assert consumer.decide(services.graph, state) is None


def test_stage_machine_publish_shared_hook() -> None:
    agent = StageMachineAgent(warmup_steps=0, plateau_patience=2)
    state = TrainingState(step=4, status="running", metrics={"loss": 0.5}, learning_rate=0.1)
    agent.observe(state)
    snaps = agent.publish_shared(state)
    topics = {snap.topic for snap in snaps}
    assert SharedTopic.STAGE_MACHINE in topics
    assert SharedTopic.AGENT_LIFECYCLE in topics
    stage_snap = next(snap for snap in snaps if snap.topic == SharedTopic.STAGE_MACHINE)
    assert stage_snap.payload["phase"] == "plateau_watch"
    assert stage_snap.payload["schema_version"] == SHARED_SCHEMA_VERSION


def test_memory_prior_topic_and_experiment_adapt_policy() -> None:
    from wetrain import (
        AdaptiveLRAgent,
        AgentSnapshot,
        Experiment,
        MemoryPriorSharedPayload,
        SharedAgentBus,
        SharedTopic,
        read_memory_prior,
    )

    bus = SharedAgentBus(strict=True)
    bus.begin_step(3)
    payload = MemoryPriorSharedPayload.from_mapping(
        {
            "recommendations": [
                {"agent_name": "adaptive-lr-agent", "action": "adjust_learning_rate", "score": -0.25, "evidence": 2}
            ]
        }
    )
    assert payload is not None
    assert payload.score_for(agent_name="adaptive-lr-agent", action="adjust_learning_rate") == -0.25
    assert bus.publish(
        AgentSnapshot.from_payload(
            agent_name="orchestrator",
            topic=SharedTopic.MEMORY_PRIOR,
            step=3,
            payload=payload.to_dict(),
        )
    )
    resolved = read_memory_prior(bus.as_readonly())
    assert resolved is not None
    assert resolved.score_for(action="adjust_learning_rate") == -0.25

    lr_agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5)
    exp = Experiment("adapt-test").agent(lr_agent, adapt_policy=True, policy_learning_rate=0.1)
    assert getattr(lr_agent, "_policy_adapter", None) is not None
    assert exp.graph.get(lr_agent.name).config.get("adapt_policy") is True
