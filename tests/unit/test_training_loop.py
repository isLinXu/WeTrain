from __future__ import annotations

from math import isnan

from wetrain import (
    AgentDecision,
    Goal,
    Graph,
    GraphNode,
    InterventionPolicy,
    Runtime,
    TrainingLoop,
    TrainingLoopRuntime,
)


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def test_training_loop_runs_steps_and_reaches_goal() -> None:
    losses = iter([1.0, 0.5])

    def step_fn(ctx):
        return {"metrics": {"loss": next(losses)}}

    runtime = Runtime(
        step_fn=step_fn,
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.5, max_steps=3),
    )

    assert isinstance(runtime, TrainingLoopRuntime)
    result = TrainingLoop(runtime).run()

    assert result.state.status == "goal_reached"
    assert result.state.step == 2
    assert result.state.metric("loss") == 0.5
    assert "goal reached" in "\n".join(result.events.timeline())


def test_non_finite_primary_metric_does_not_poison_managed_goal_state() -> None:
    losses = iter([1.0, float("nan")])
    runtime = Runtime(
        step_fn=lambda ctx: {"metrics": {"loss": next(losses)}},
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.5, max_steps=2),
    )

    result = runtime.run()

    assert result.state.status == "max_steps_reached"
    assert result.state.best_metric == 1.0
    assert result.state.goal_progress is None
    # Keep raw telemetry so a configured loss-spike recovery Agent can see divergence.
    assert isnan(result.state.history["loss"][-1][1])


def test_training_loop_drives_agent_orchestration() -> None:
    class LRAgent:
        name = "loop-lr-agent"

        def observe(self, state):
            return None

        def decide(self, graph, state):
            if state.step != 1:
                return None
            return AgentDecision(
                action="adjust_learning_rate",
                reason="loop agent path",
                payload={"learning_rate": 0.02},
            )

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    def step_fn(ctx):
        return {"metrics": {"loss": 1.0}}

    runtime = Runtime(
        step_fn=step_fn,
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=1),
        intervention_policy=InterventionPolicy.learning_rate(max_calls=1),
    )

    result = TrainingLoop(runtime).run(agents=[LRAgent()])

    assert result.state.status == "max_steps_reached"
    assert result.graph.get("optimizer").config["learning_rate"] == 0.02
    assert "loop-lr-agent executed adjust_learning_rate" in "\n".join(result.events.timeline())


def test_runtime_finish_shuts_down_backend_once() -> None:
    class Backend:
        def __init__(self) -> None:
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    backend = Backend()
    runtime = Runtime(
        step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=1),
        backend=backend,
    )

    runtime.finish_result()
    runtime.finish_result()

    assert backend.shutdown_calls == 1
