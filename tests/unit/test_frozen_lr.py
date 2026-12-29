from types import SimpleNamespace

import pytest

from wetrain import Experiment, FrozenLRAgent, Goal, Graph, InterventionPolicy, TrainingState
from wetrain.server.agent_config import build_agents
from wetrain.torch.torch_agent_spec import build_agent_from_spec, export_agent_spec


@pytest.mark.parametrize("rates", [[], "0.1", [False], [float("nan")], [-0.5], [float("inf")]])
def test_invalid_trace(rates):
    with pytest.raises(ValueError):
        FrozenLRAgent(rates)


def test_trace_identity_and_absolute_step_after_resume():
    rates = [0.1, 0.1, 0.05, 0.025]
    (agent,) = build_agents([dict(type="FrozenLRAgent", rates=rates)], Goal())
    rates[-1] = 0.9
    restored = build_agent_from_spec(export_agent_spec(agent))
    assert restored.checkpoint_config() == agent.checkpoint_config()
    for step, current, expected in [
        (0, 0.1, None),
        (1, 0.1, None),
        (2, 0.1, 0.05),
        (3, 0.05, 0.025),
        (4, 0.025, None),
        (10, 0.1, None),
    ]:
        decision = restored.decide(Graph(), TrainingState(step=step, learning_rate=current))
        assert (decision.payload["learning_rate"] if decision else None) == expected


def test_budget_blocks_second_frozen_writeback(tmp_path):
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}, {"lr": 0.02}])
    adapter = (
        Experiment("frozen-budget")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", max_steps=4)
        .interventions(InterventionPolicy.learning_rate(max_calls=1))
        .agent(FrozenLRAgent([0.1, 0.05, 0.025, 0.025]))
        .foreign_adapter(optimizer=optimizer)
    )
    for step in range(1, 5):
        adapter.report_step(
            {"loss": 1.0}, step=step, learning_rate=optimizer.param_groups[0]["lr"], save_checkpoint=False
        )
        assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.05, 0.01])
    assert adapter.bridge.intervention_tracker.counts["adjust_learning_rate"] == 1
    adapter.finish()


def test_resume_rejects_a_different_frozen_trace(tmp_path):
    def experiment(rates, steps):
        return (
            Experiment("resume-frozen")
            .artifacts(tmp_path)
            .optimizer("sgd", learning_rate=rates[0])
            .goal(primary_metric="loss", max_steps=steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=3))
            .agent(FrozenLRAgent(rates))
            .runtime(lambda ctx: {"metrics": {"loss": 1.0}})
        )

    rates = [0.1, 0.05, 0.05, 0.025]
    experiment(rates, 2).run()
    with pytest.raises(ValueError, match="agent configuration does not match"):
        experiment([0.1, 0.05, 0.04, 0.025], 4).resume().run()
    restored = experiment(rates, 4).resume().run()
    assert restored.state.step == 4
    assert restored.graph.get("optimizer").config["learning_rate"] == 0.025
