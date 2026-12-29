from __future__ import annotations

# ruff: noqa: F401
import pytest

pytestmark = pytest.mark.integration

import json
import shutil
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AdapterSpec,
    AdaptiveLRAgent,
    AdaptiveSearchConfig,
    AgentDecision,
    AgentPlanBundle,
    AgentProposal,
    ArtifactRegistry,
    AsyncAgentConfig,
    CheckpointManager,
    CurriculumAgent,
    DashboardExporter,
    DashboardSnapshot,
    DeepSpeedLaunchConfig,
    DeferLowPriorityStrategy,
    DistributedRunResult,
    EventLog,
    EventLogConfig,
    ExecutionConfig,
    Experiment,
    ExperimentMemory,
    FreezeModuleAgent,
    Goal,
    Graph,
    GraphNode,
    HardSampleMiningAgent,
    HumanSupervisor,
    InjectLoRAAgent,
    InterventionPolicy,
    LLMAdvisorAgent,
    LoRALinear,
    MemoryAgent,
    MemoryGraph,
    MemoryGraphExporter,
    MergeSameActionStrategy,
    MultiRunDashboardExporter,
    RecoveryAgent,
    RemoveLoRAAgent,
    ReplayComparison,
    ReplayEngine,
    ReplayFrame,
    ReportAgent,
    RollbackPolicy,
    Runtime,
    RuntimeAgentCoordinator,
    RuntimeAgentIntent,
    RuntimeBlackboard,
    RuntimeConflict,
    SchedulerGammaAgent,
    SearchResult,
    SearchSpace,
    SQLiteMemoryStore,
    StateHistoryConfig,
    SwitchOptimizerAgent,
    TorchExecutionSpec,
    TorchExperiment,
    TorchrunLaunchConfig,
    TorchSchedulerSpec,
    TrainingState,
    UnfreezeModuleAgent,
    build_components_from_spec,
    build_scheduler_from_spec,
    deepspeed_command,
    experiment_from_spec,
    run_adaptive_spec_search,
    run_distributed_spec,
    run_spec,
    run_spec_search,
    torchrun_command,
)
from wetrain.cli import main as wetrain_cli


class TestExperimentRuntimeFlow(unittest.TestCase):
    def test_end_to_end_experiment_runs(self) -> None:
        model_state = {"value": 10.0}

        def step_fn(ctx):
            lr = ctx.graph.get("optimizer").config["learning_rate"]
            model_state["value"] -= lr
            loss = abs(model_state["value"])
            return {"metrics": {"loss": loss}, "diagnostics": {"value": model_state["value"]}}

        result = (
            Experiment("toy")
            .model("scalar_model", value=10.0)
            .optimizer("sgd", learning_rate=1.0)
            .goal(primary_metric="loss", direction="min", target=7.0, max_steps=5)
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.state.status, "goal_reached")
        self.assertLessEqual(result.state.metric("loss"), 7.0)

    def test_runtime_records_state_history_for_agent_queries(self) -> None:
        losses = iter([1.0, 0.7, 0.4])

        def step_fn(ctx):
            loss = next(losses)
            return {
                "metrics": {"loss": loss},
                "optimization": {"learning_rate": 0.1 / ctx.state.step},
            }

        result = (
            Experiment("state-history-runtime")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
            .runtime(step_fn)
            .run()
        )
        self.assertAlmostEqual(result.state.query("loss", aggregation="sliding_mean", window=2), 0.55)
        self.assertAlmostEqual(result.state.query("metrics.loss", aggregation="delta", window=3), -0.6)
        self.assertEqual(len(result.state.history["metrics.loss"]), 3)

    def test_experiment_configures_state_history_collection(self) -> None:
        def step_fn(ctx):
            return {
                "metrics": {"loss": float(ctx.state.step)},
                "optimization": {"learning_rate": 0.1 / ctx.state.step},
            }

        result = (
            Experiment("state-history-config-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .state_history(layers=["metrics"], include_scalars=False, max_points=2)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=4)
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("state_history").config["max_points"], 2)
        self.assertEqual(result.state.history["metrics.loss"], [(3, 3.0), (4, 4.0)])
        self.assertNotIn("optimization.learning_rate", result.state.history)
        self.assertEqual(result.state.to_dict()["history_config"]["layers"], ["metrics"])

    def test_experiment_configures_bounded_timeline(self) -> None:
        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("bounded-timeline-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .timeline(max_events=3)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=4)
            .runtime(step_fn)
            .run()
        )

        self.assertLessEqual(len(result.events.events), 3)
        self.assertGreater(result.events.stats()["dropped_events"], 0)
        self.assertEqual(result.events.stats()["max_events"], 3)
        self.assertEqual(result.graph.get("timeline").config["max_events"], 3)

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))
        runtime = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=2),
            event_log=EventLog(config=EventLogConfig(max_events=2)),
        )
        runtime.run()
        self.assertEqual(runtime.artifact_manifest()["event_log"]["max_events"], 2)

    def test_experiment_builder_enables_async_agent_decisions(self) -> None:
        class OneShotAgent:
            name = "one-shot-async-agent"

            def __init__(self):
                self.done = False

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if self.done:
                    return None
                self.done = True
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="async builder path",
                    payload={"learning_rate": 0.02},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

            def plan(self, goal):
                return {"agent": self.name, "actions": ["adjust_learning_rate"]}

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("async-agent-builder-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .async_agents(decision_interval=1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=1))
            .agent(OneShotAgent())
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("async_agents").config["enabled"], True)
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.02)
        self.assertIn("agent_async_decision", "\n".join(result.events.timeline()))

    def test_intervention_rollback_restores_learning_rate_on_metric_regression(self) -> None:
        class BadLRAgent:
            name = "bad-lr-agent"

            def __init__(self):
                self.done = False

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if self.done or state.step != 1:
                    return None
                self.done = True
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="bad exploration",
                    payload={"learning_rate": 0.5},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

            def plan(self, goal):
                return {"agent": self.name, "actions": ["adjust_learning_rate"]}

        def step_fn(ctx):
            lr = ctx.graph.get("optimizer").config["learning_rate"]
            loss = 1.0 if lr <= 0.1 else 2.0
            return {"metrics": {"loss": loss}}

        result = (
            Experiment("rollback-bad-lr-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .rollback(window_steps=1, max_regression=0.0)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
            .interventions(InterventionPolicy.learning_rate(max_calls=1))
            .agent(BadLRAgent())
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.1)
        self.assertEqual(result.state.query("rollback")["action"], "adjust_learning_rate")
        self.assertIn("rollback", "\n".join(result.events.timeline()))

    def test_intervention_rollback_clears_successful_learning_rate_change(self) -> None:
        class GoodLRAgent:
            name = "good-lr-agent"

            def __init__(self):
                self.done = False

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if self.done or state.step != 1:
                    return None
                self.done = True
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="good exploration",
                    payload={"learning_rate": 0.05},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

            def plan(self, goal):
                return {"agent": self.name, "actions": ["adjust_learning_rate"]}

        losses = {1: 1.0, 2: 0.8, 3: 0.7}

        def step_fn(ctx):
            return {"metrics": {"loss": losses[ctx.state.step]}}

        result = (
            Experiment("rollback-good-lr-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .rollback(window_steps=1, max_regression=0.0, magnitude_guard_factor=None)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
            .interventions(InterventionPolicy.learning_rate(max_calls=1))
            .agent(GoodLRAgent())
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.05)
        self.assertEqual(result.state.query("pending_rollbacks"), 0)
        self.assertIn("rollback_cleared", "\n".join(result.events.timeline()))

    def test_runtime_recovers_and_persists_memory(self) -> None:
        artifacts = Path("artifacts/test-recovery")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        model_state = {"value": 0}
        # Failure injection belongs to the external harness: checkpoint restore
        # intentionally rewinds diagnostics, and the failed step is retried.
        failed_once = False

        def step_fn(ctx):
            nonlocal failed_once
            model_state["value"] += 1
            if ctx.state.step == 3 and not failed_once:
                failed_once = True
                ctx.state.diagnostics["failure_once"] = True
                raise RuntimeError("boom")
            return {
                "metrics": {"loss": float(max(0, 5 - model_state["value"]))},
                "diagnostics": {"value": model_state["value"]},
            }

        result = (
            Experiment("test-recovery")
            .artifacts("artifacts")
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=1.0)
            .goal(primary_metric="loss", direction="min", target=1.0, max_steps=6)
            .interventions(InterventionPolicy.restore_checkpoint(max_calls=2))
            .agent(MemoryAgent())
            .agent(RecoveryAgent())
            .agent(ReportAgent())
            .supervisor(HumanSupervisor(auto_approve={"persist_memory", "restore_checkpoint", "record_report"}))
            .runtime(step_fn)
            .run()
        )
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.report)
        memory_file = Path("artifacts/test-recovery/memory/records.jsonl")
        self.assertTrue(memory_file.exists())
        self.assertGreater(len(memory_file.read_text(encoding="utf-8").splitlines()), 0)

