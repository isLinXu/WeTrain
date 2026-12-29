from __future__ import annotations

import threading
import time
from typing import Any

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy
from wetrain.governance.capabilities import LearningRateBinding


class _SlowLRAgent(BaseAgent):
    name = "slow-lr-agent"

    def __init__(self, delay_seconds: float = 0.05, factor: float = 0.5) -> None:
        super().__init__()
        self.delay_seconds = delay_seconds
        self.factor = factor
        self.decide_calls = 0
        self.completed = threading.Event()

    def observe(self, state: Any) -> None:
        self._last_lr = state.learning_rate

    def decide(self, graph: Any, state: Any) -> AgentDecision | None:
        self.decide_calls += 1
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        self.completed.set()
        if state.learning_rate is None:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="slow async recommendation",
            payload={"learning_rate": float(state.learning_rate) * self.factor},
        )

    def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])


def test_bridge_async_agents_non_blocking_and_governed_apply(tmp_path) -> None:
    agent = _SlowLRAgent(delay_seconds=0.06, factor=0.5)
    bridge = (
        Experiment("bridge-async-nonblocking", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("m", weight=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=1.0))
        .async_agents(enabled=True, decision_interval=1, max_pending_states=1, drain_on_shutdown=True)
        .agent(agent)
        .bridge()
    )

    t0 = time.perf_counter()
    res1 = bridge.observe_step(step=1, metrics={"loss": 1.0}, optimization={"learning_rate": 0.1})
    elapsed = time.perf_counter() - t0

    # Submitting to background worker must not block on the 60ms agent sleep.
    assert elapsed < 0.05
    assert not res1.should_stop
    assert bridge.async_agent_stats() is not None

    # Wait for background worker to produce its decision, then observe step 2 to drain & apply.
    assert agent.completed.wait(timeout=2.0)
    time.sleep(0.01)
    bridge.observe_step(step=2, metrics={"loss": 0.9}, optimization={"learning_rate": 0.1})

    assert bridge.graph.get("optimizer").config["learning_rate"] == 0.05
    result = bridge.finish()
    assert result.state.status in {"max_steps_reached", "goal_reached"}
    assert bridge._active_async_agent_worker is None


def test_bridge_async_agents_decision_interval_throttling(tmp_path) -> None:
    agent = _SlowLRAgent(delay_seconds=0.0, factor=0.9)
    bridge = (
        Experiment("bridge-async-interval", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("m", weight=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=5, min_lr=1e-4, max_lr=1.0))
        .async_agents(enabled=True, decision_interval=3, max_pending_states=2, drain_on_shutdown=True)
        .agent(agent)
        .bridge()
    )

    for step in range(1, 7):
        bridge.observe_step(step=step, metrics={"loss": 1.0 / step}, optimization={"learning_rate": 0.1})
        time.sleep(0.01)

    stats = bridge.async_agent_stats()
    assert stats is not None
    # With decision_interval=3 over steps 1..6, only steps 3 and 6 should submit.
    assert stats["submitted_states"] == 2
    bridge.finish()


def test_bridge_async_agents_max_staleness_drops_old_decision(tmp_path) -> None:
    gate = threading.Event()
    started = threading.Event()

    class _GatedLRAgent(_SlowLRAgent):
        def decide(self, graph: Any, state: Any) -> AgentDecision | None:
            started.set()
            gate.wait(timeout=2.0)
            return super().decide(graph, state)

    agent = _GatedLRAgent(delay_seconds=0.0, factor=0.5)
    bridge = (
        Experiment("bridge-async-stale", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("m", weight=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=5, min_lr=1e-4, max_lr=1.0))
        .async_agents(enabled=True, decision_interval=1, max_pending_states=1, max_staleness=1)
        .agent(agent)
        .bridge()
    )

    bridge.observe_step(step=1, metrics={"loss": 1.0}, optimization={"learning_rate": 0.1})
    assert started.wait(timeout=2.0)
    # Advance to step 4 without queuing newer tasks while step 1 decision is still blocked.
    bridge.observe_step(step=2, metrics={"loss": 0.9}, optimization={"learning_rate": 0.1}, run_agents=False)
    bridge.observe_step(step=3, metrics={"loss": 0.8}, optimization={"learning_rate": 0.1}, run_agents=False)
    gate.set()
    assert agent.completed.wait(timeout=2.0)
    time.sleep(0.01)
    bridge.observe_step(step=4, metrics={"loss": 0.7}, optimization={"learning_rate": 0.1})

    # Step 1 outcome has lag 3 > max_staleness=1, so it must be dropped and LR stays 0.1.
    assert bridge.graph.get("optimizer").config["learning_rate"] == 0.1
    assert bridge.intervention_tracker.counts == {}
    bridge.finish()


def test_foreign_adapter_supports_async_agents(tmp_path) -> None:
    lr_box = {"lr": 0.1}
    binding = LearningRateBinding(
        read=lambda: lr_box["lr"],
        write=lambda value: lr_box.__setitem__("lr", float(value)),
        target="box-lr",
    )
    agent = _SlowLRAgent(delay_seconds=0.02, factor=0.5)
    adapter = (
        Experiment("foreign-async", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("m", weight=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-4, max_lr=1.0))
        .async_agents(enabled=True, decision_interval=1, drain_on_shutdown=True)
        .agent(agent)
        .foreign_adapter(learning_rate_binding=binding)
    )

    adapter.report_step({"loss": 1.0}, step=1)
    assert agent.completed.wait(timeout=2.0)
    time.sleep(0.01)
    adapter.report_step({"loss": 0.9}, step=2)
    assert lr_box["lr"] == 0.05
    adapter.finish()
