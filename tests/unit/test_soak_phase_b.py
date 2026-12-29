"""Soak-style unit tests: conflict pressure, retention, rollback+resume combo."""

from __future__ import annotations

from pathlib import Path

from wetrain import AdaptiveLRAgent, AgentDecision, Experiment, InterventionPolicy


def _samples() -> list[tuple[float, float]]:
    return [(x / 10.0, 0.5 * x / 10.0 + 1.0) for x in range(-30, 31)]


def _step_fn(samples: list[tuple[float, float]]):
    def training_step(ctx):
        model = ctx.graph.get("linear_model").config
        lr = ctx.graph.get("optimizer").config["learning_rate"]
        grad_w = grad_b = loss = 0.0
        for x, y in samples:
            err = model["weight"] * x + model["bias"] - y
            loss += err * err
            grad_w += 2.0 * err * x
            grad_b += 2.0 * err
        n = float(len(samples))
        model["weight"] -= lr * (grad_w / n)
        model["bias"] -= lr * (grad_b / n)
        return {"metrics": {"loss": loss / n}}

    return training_step


class _AlwaysLRAgent:
    name = "always-lr"

    def __init__(self, lr: float, *, every: int = 1, name: str | None = None) -> None:
        self.lr = lr
        self.every = every
        if name is not None:
            self.name = name

    def observe(self, state):
        return None

    def decide(self, graph, state):
        if state.step % self.every != 0:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="soak pressure",
            payload={"learning_rate": self.lr},
        )

    def apply(self, graph, runtime, decision):
        runtime.set_learning_rate(decision.payload["learning_rate"])

    def plan(self, goal):
        return {"agent": self.name, "actions": ["adjust_learning_rate"]}


def test_event_log_retention_under_long_run(tmp_path: Path) -> None:
    samples = _samples()
    result = (
        Experiment("soak-retention")
        .artifacts(tmp_path)
        .dataset("toy", samples=samples)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=120)
        .timeline(max_events=40)
        .runtime(_step_fn(samples))
        .run()
    )
    assert len(result.events.events) <= 40
    assert result.state.step == 120 or result.state.status in {"goal_reached", "max_steps_reached"}


def test_multi_agent_conflict_pressure_survives(tmp_path: Path) -> None:
    samples = _samples()
    result = (
        Experiment("soak-conflict")
        .artifacts(tmp_path)
        .dataset("toy", samples=samples)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=40)
        .agent(_AlwaysLRAgent(0.05, every=1, name="lr-a"))
        .agent(_AlwaysLRAgent(0.02, every=1, name="lr-b"))
        .agent(AdaptiveLRAgent(patience=2, min_lr=1e-4))
        .runtime(_step_fn(samples))
        .run()
    )
    assert result.state.status in {"goal_reached", "max_steps_reached"}
    timeline = "\n".join(result.events.timeline())
    assert "agent_intent" in timeline or "agent_action" in timeline
    assert result.graph.get("optimizer").config["learning_rate"] >= 1e-4


def test_rollback_then_resume_combo(tmp_path: Path) -> None:
    samples = _samples()

    class BadThenQuiet:
        name = "bad-then-quiet"

        def __init__(self) -> None:
            self.fired = False

        def observe(self, state):
            return None

        def decide(self, graph, state):
            if self.fired or state.step != 3:
                return None
            self.fired = True
            return AgentDecision(
                action="adjust_learning_rate",
                reason="bad spike",
                payload={"learning_rate": 5.0},
            )

        def apply(self, graph, runtime, decision):
            runtime.set_learning_rate(decision.payload["learning_rate"])

        def plan(self, goal):
            return {"agent": self.name, "actions": ["adjust_learning_rate"]}

    first = (
        Experiment("soak-rb-resume")
        .artifacts(tmp_path)
        .dataset("toy", samples=samples)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.05)
        .rollback(window_steps=2, max_regression=0.0, magnitude_guard_factor=10.0)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=15)
        .agent(BadThenQuiet())
        .interventions(InterventionPolicy.learning_rate(max_calls=2))
        .runtime(_step_fn(samples))
        .run()
    )
    assert first.state.step == 15
    timeline = "\n".join(first.events.timeline())
    assert "rollback" in timeline or "rollback_magnitude_watch" in timeline or "rollback_watch" in timeline

    counter = {"n": 0}
    samples2 = _samples()

    def counting_step(ctx):
        counter["n"] += 1
        return _step_fn(samples2)(ctx)

    second = (
        Experiment("soak-rb-resume")
        .artifacts(tmp_path)
        .dataset("toy", samples=samples2)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=25)
        .runtime(counting_step)
        .resume(enabled=True)
        .run()
    )
    assert counter["n"] == 10
    assert second.state.step == 25


def test_competing_lr_agents_finish_cleanly(tmp_path: Path) -> None:
    samples = _samples()
    result = (
        Experiment("soak-priority")
        .artifacts(tmp_path)
        .dataset("toy", samples=samples)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=20)
        .agent(_AlwaysLRAgent(0.01, every=2, name="lr-low"))
        .agent(_AlwaysLRAgent(0.08, every=3, name="lr-high"))
        .runtime(_step_fn(samples))
        .run()
    )
    assert result.state.status in {"goal_reached", "max_steps_reached"}
