from __future__ import annotations

from wetrain import (
    AgentState,
    Graph,
    GraphNode,
    InterventionPolicy,
    InterventionTracker,
    PolicyPhase,
    StageMachineAgent,
    TrainingState,
)


class FakeMutations:
    def __init__(self, state: TrainingState) -> None:
        self.state = state
        self.learning_rates: list[float] = []

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(float(value))
        self.state.learning_rate = float(value)
        self.state.optimization["learning_rate"] = float(value)

    def set_agent_lifecycle(self, value: dict) -> None:
        states = dict(self.state.diagnostics.get("agent_states", {}))
        states["stage-machine-agent"] = value
        self.state.diagnostics["agent_states"] = states

    def set_diagnostic(self, name: str, value) -> None:
        self.state.diagnostics[name] = value


def _graph(lr: float = 0.1) -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": lr}))


def _state(*, step: int, loss: float, lr: float = 0.1) -> TrainingState:
    return TrainingState(
        step=step,
        status="running",
        metrics={"loss": loss},
        learning_rate=lr,
        optimization={"learning_rate": lr},
    )


def test_stage_machine_warmup_then_plateau_then_aggressive_reduce() -> None:
    agent = StageMachineAgent(
        warmup_steps=3,
        plateau_patience=2,
        recover_patience=3,
        aggressive_factor=0.25,
        min_delta=1e-4,
        min_lr=1e-5,
        cooldown_steps=0,
        target_lr=0.1,
        start_lr=0.01,
    )
    g = _graph(0.1)
    assert agent.phase is PolicyPhase.WARMUP

    # Warmup ramp across steps 1..3
    lr = 0.1
    for step in (1, 2, 3):
        st = _state(step=step, loss=1.0, lr=lr)
        agent.observe(st)
        decision = agent.decide(g, st)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["policy_phase"] == "warmup"
        mut = FakeMutations(st)
        agent.apply(g, mut, decision)
        lr = mut.learning_rates[-1]
        assert lr > 0

    assert agent.phase is PolicyPhase.WARMUP

    # Step 4 leaves warmup
    st = _state(step=4, loss=1.0, lr=lr)
    agent.observe(st)
    assert agent.phase is PolicyPhase.PLATEAU_WATCH
    assert st.diagnostics["stage_machine"]["phase"] == "plateau_watch"

    # Flat loss builds stall → aggressive reduce
    for step in (5, 6):
        st = _state(step=step, loss=1.0, lr=lr)
        agent.observe(st)
    assert agent.phase is PolicyPhase.AGGRESSIVE_REDUCE

    st = _state(step=7, loss=1.0, lr=lr)
    agent.observe(st)
    decision = agent.decide(g, st)
    assert decision is not None
    assert decision.payload["policy_phase"] == "aggressive_reduce"
    assert abs(decision.payload["learning_rate"] - lr * 0.25) < 1e-12
    mut = FakeMutations(st)
    agent.apply(g, mut, decision)
    assert abs(mut.learning_rates[-1] - lr * 0.25) < 1e-12
    assert agent.phase is PolicyPhase.RECOVER
    assert st.diagnostics["stage_machine"]["phase"] == "recover"


def test_recover_returns_to_plateau_on_improvement() -> None:
    agent = StageMachineAgent(
        warmup_steps=0,
        plateau_patience=1,
        recover_patience=5,
        aggressive_factor=0.5,
        min_delta=0.01,
        cooldown_steps=0,
    )
    g = _graph(0.1)

    # Instant plateau → aggressive (stall once with no improvement)
    st = _state(step=1, loss=1.0, lr=0.1)
    agent.observe(st)
    st = _state(step=2, loss=1.0, lr=0.1)
    agent.observe(st)
    assert agent.phase is PolicyPhase.AGGRESSIVE_REDUCE

    decision = agent.decide(g, st)
    assert decision is not None
    mut = FakeMutations(st)
    agent.apply(g, mut, decision)
    assert agent.phase is PolicyPhase.RECOVER

    # Improvement vs recover entry best → plateau_watch
    st = _state(step=3, loss=0.5, lr=0.05)
    agent.observe(st)
    assert agent.phase is PolicyPhase.PLATEAU_WATCH


def test_governance_block_does_not_advance_to_recover() -> None:
    """If apply never runs, aggressive_reduce must not become recover."""
    agent = StageMachineAgent(
        warmup_steps=0,
        plateau_patience=1,
        aggressive_factor=0.5,
        cooldown_steps=0,
        min_delta=0.0,
    )
    g = _graph(0.1)
    st = _state(step=1, loss=1.0, lr=0.1)
    agent.observe(st)
    st = _state(step=2, loss=1.0, lr=0.1)
    agent.observe(st)
    assert agent.phase is PolicyPhase.AGGRESSIVE_REDUCE

    decision = agent.decide(g, st)
    assert decision is not None

    # Simulate InterventionPolicy blocking apply — phase stays aggressive.
    policy = InterventionPolicy.learning_rate(max_calls=0, cooldown_steps=0, min_lr=1e-6, max_lr=1.0)
    review = policy.review(decision, st, InterventionTracker())
    assert review.allowed is False
    assert agent.phase is PolicyPhase.AGGRESSIVE_REDUCE


def test_warmup_ignores_lifecycle_cooldown() -> None:
    agent = StageMachineAgent(
        warmup_steps=3,
        plateau_patience=5,
        cooldown_steps=5,
        target_lr=0.1,
        start_lr=0.0,
    )
    g = _graph(0.1)
    lr = 0.1
    for step in (1, 2, 3):
        st = _state(step=step, loss=1.0, lr=lr)
        agent.observe(st)
        decision = agent.decide(g, st)
        assert decision is not None, f"warmup blocked at step={step} state={agent.agent_state}"
        mut = FakeMutations(st)
        agent.apply(g, mut, decision)
        lr = mut.learning_rates[-1]
        assert agent.agent_state is AgentState.IDLE


def test_illegal_phase_transition_raises() -> None:
    agent = StageMachineAgent(warmup_steps=0, plateau_patience=2)
    try:
        agent.transition_phase(PolicyPhase.WARMUP, step=1)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_plan_exposes_phases() -> None:
    from wetrain import Goal

    agent = StageMachineAgent(warmup_steps=5, plateau_patience=3)
    plan = agent.plan(Goal(primary_metric="loss", direction="min", max_steps=10))
    assert plan["phase"] == "warmup"
    assert plan["phases"] == ["warmup", "plateau_watch", "aggressive_reduce", "recover"]
    assert "adjust_learning_rate" in plan["actions"]
