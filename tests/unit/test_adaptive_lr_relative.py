import pytest

from wetrain import AdaptiveLRAgent, Experiment, Goal, Graph, InterventionPolicy, TrainingState
from wetrain.server.agent_config import build_agents


@pytest.mark.parametrize(
    ("direction", "start", "end", "should_reduce"),
    [
        ("min", 100, 98, True),
        ("min", 100, 90, False),
        ("max", -100, -98, True),
        ("max", -100, -90, False),
        ("max", 0, 1, False),
        ("min", 0, 1, True),
    ],
)
@pytest.mark.parametrize("scale", [0.01, 10])
def test_relative_plateau_uses_window_start(direction, start, end, should_reduce, scale):
    agent = AdaptiveLRAgent(window=2, direction=direction, threshold_mode="rel", min_delta=0.05)
    state = TrainingState(learning_rate=0.1)
    for value in (start, end):
        state.metrics["loss"] = value * scale
        agent.observe(state)
    assert (agent.decide(Graph(), state) is not None) == should_reduce


def test_relative_threshold_survives_resume_and_governance(tmp_path):
    (agent,) = build_agents([dict(type="AdaptiveLRAgent", window=2, threshold_mode="rel", min_delta=0.05)], Goal())
    restored = AdaptiveLRAgent(window=2, threshold_mode="rel", min_delta=0.05)
    restored.load_checkpoint_state(agent.checkpoint_state())
    assert restored.threshold_mode == "rel"
    bridge = (
        Experiment("threshold")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", max_steps=4)
        .interventions(InterventionPolicy.learning_rate(max_calls=1))
        .agent(restored)
        .bridge()
    )
    for v in (100, 98, 97, 96):
        bridge.observe_step(metrics={"loss": v}, save_checkpoint=False)
    assert bridge.learning_rate() == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    bridge.finish()


def test_old_absolute_checkpoint_and_invalid_mode():
    legacy = AdaptiveLRAgent().checkpoint_state()
    assert "threshold_mode" not in legacy["configuration"]
    restored = AdaptiveLRAgent(threshold_mode="rel")
    restored.load_checkpoint_state(legacy)
    assert restored.threshold_mode == "abs"
    legacy["configuration"]["threshold_mode"] = "unknown"
    with pytest.raises(ValueError, match="threshold_mode"):
        restored.load_checkpoint_state(legacy)
    with pytest.raises(ValueError, match="threshold_mode"):
        AdaptiveLRAgent(threshold_mode="unknown")


def test_first_eligible_step_uses_preceding_observations():
    (agent,) = build_agents([dict(type="AdaptiveLRAgent", min_steps=4, window=2)], Goal())
    state = TrainingState(learning_rate=0.1)
    for step in range(1, 4):
        state.step = step
        state.metrics["loss"] = 1.0
        agent.observe(state)
        assert agent.decide(Graph(), state) is None
    restored = AdaptiveLRAgent()
    restored.load_checkpoint_state(agent.checkpoint_state())
    assert restored.checkpoint_config() == agent.checkpoint_config()
    assert restored.min_steps == 4
    state.step = 4
    restored.observe(state)
    assert restored.decide(Graph(), state).payload["learning_rate"] == 0.05
    restored.load_checkpoint_state(AdaptiveLRAgent().checkpoint_state())
    assert restored.checkpoint_config() == AdaptiveLRAgent().checkpoint_config()
    assert restored.min_steps == 0


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_min_steps(value):
    with pytest.raises(ValueError, match="min_steps"):
        AdaptiveLRAgent(min_steps=value)
    checkpoint = AdaptiveLRAgent().checkpoint_state()
    checkpoint["configuration"]["min_steps"] = value
    with pytest.raises(ValueError, match="min_steps"):
        AdaptiveLRAgent().load_checkpoint_state(checkpoint)
