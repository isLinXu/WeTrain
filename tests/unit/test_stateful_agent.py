from __future__ import annotations

import pytest

from wetrain import (
    AgentState,
    CurriculumAgent,
    Graph,
    GraphNode,
    HardSampleMiningAgent,
    SchedulerGammaAgent,
    StatefulAgent,
    TrainingState,
    UnfreezeModuleAgent,
)


class FakeMutations:
    def __init__(self, state: TrainingState) -> None:
        self.state = state
        self.curriculum_values: list[float] = []

    def set_data_curriculum(self, *, difficulty_scale: float) -> float:
        self.curriculum_values.append(difficulty_scale)
        self.state.data["difficulty_scale"] = difficulty_scale
        self.state.diagnostics["difficulty_scale"] = difficulty_scale
        return difficulty_scale

    def set_agent_lifecycle(self, value: dict) -> None:
        states = dict(self.state.diagnostics.get("agent_states", {}))
        states["curriculum-agent"] = value
        self.state.diagnostics["agent_states"] = states


def graph(*, scheduler_gamma: float | None = None) -> Graph:
    config = {"learning_rate": 0.1, "scheduler": "StepLR"}
    if scheduler_gamma is not None:
        config["scheduler_gamma"] = scheduler_gamma
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config=config))


def state(*, step: int = 1, loss: float = 1.0, difficulty_scale: float = 1.0) -> TrainingState:
    return TrainingState(
        step=step,
        status="running",
        metrics={"loss": loss},
        data={"difficulty_scale": difficulty_scale},
    )


def test_stateful_agent_reacts_again_after_cooldown_and_state_change() -> None:
    training_state = state(step=1, difficulty_scale=1.0)
    mutations = FakeMutations(training_state)
    agent = CurriculumAgent(trigger_loss=0.5, difficulty_scale=0.75, cooldown_steps=2)

    assert isinstance(agent, StatefulAgent)
    first = agent.decide(graph(), training_state)
    assert first is not None
    agent.apply(graph(), mutations, first)

    assert mutations.curriculum_values == [0.75]
    assert agent.action_count == 1
    assert agent.last_action_step == 1
    assert agent.agent_state is AgentState.COOLDOWN
    assert training_state.diagnostics["agent_states"]["curriculum-agent"] == {
        "state": "cooldown",
        "cooldown_steps": 2,
        "cooldown_remaining": 2,
        "last_action": "set_data_curriculum",
        "last_action_step": 1,
        "action_count": 1,
    }

    training_state.step = 2
    training_state.data["difficulty_scale"] = 1.0
    assert agent.decide(graph(), training_state) is None
    assert agent.agent_state is AgentState.COOLDOWN
    assert training_state.diagnostics["agent_states"]["curriculum-agent"]["cooldown_remaining"] == 1

    training_state.step = 3
    second = agent.decide(graph(), training_state)
    assert second is not None
    assert training_state.diagnostics["agent_states"]["curriculum-agent"]["state"] == "acting"
    assert training_state.diagnostics["agent_states"]["curriculum-agent"]["cooldown_remaining"] == 0
    agent.apply(graph(), mutations, second)

    assert mutations.curriculum_values == [0.75, 0.75]
    assert agent.action_count == 2
    assert agent.last_action_step == 3
    assert training_state.diagnostics["agent_states"]["curriculum-agent"]["action_count"] == 2


def test_stateful_agent_does_not_repeat_same_curriculum_value() -> None:
    agent = CurriculumAgent(trigger_loss=0.5, difficulty_scale=0.75)

    assert agent.decide(graph(), state(difficulty_scale=0.75)) is None


def test_scheduler_gamma_agent_skips_already_applied_gamma() -> None:
    agent = SchedulerGammaAgent(trigger_loss=0.5, gamma=0.25)

    assert agent.decide(graph(scheduler_gamma=0.25), state()) is None
    assert agent.decide(graph(scheduler_gamma=0.5), state()) is not None


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CurriculumAgent(trigger_loss=0.5, difficulty_scale=-0.1),
        lambda: HardSampleMiningAgent(trigger_loss=0.5, hard_sample_weight=-0.1),
        lambda: SchedulerGammaAgent(trigger_loss=0.5, gamma=-0.1),
        lambda: CurriculumAgent(trigger_loss=float("nan"), difficulty_scale=1.0),
    ],
)
def test_scalar_control_agents_reject_invalid_configuration(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_unfreeze_agent_only_targets_selected_frozen_modules() -> None:
    training_state = state(loss=0.1)
    training_state.diagnostics["frozen_parameter_names"] = ["other.weight"]
    agent = UnfreezeModuleAgent(module_names=["target"], loss_threshold=0.2)

    assert agent.decide(graph(), training_state) is None

    training_state.diagnostics["frozen_parameter_names"] = ["target.weight"]
    assert agent.decide(graph(), training_state) is not None
