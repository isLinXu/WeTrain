from __future__ import annotations

import pytest

pytest.importorskip("torch")

# ruff: noqa: F401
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
    InterventionRule,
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


def optimizer_switch_policy() -> InterventionPolicy:
    return InterventionPolicy(
        rules={
            "switch_optimizer": InterventionRule(),
            "adjust_learning_rate": InterventionRule(),
        }
    )


class GraphTests(unittest.TestCase):
    def test_graph_mutation_updates_optimizer(self) -> None:
        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))
        graph.mutate_node("optimizer", learning_rate=0.05)
        self.assertEqual(graph.get("optimizer").config["learning_rate"], 0.05)


class EventLogTests(unittest.TestCase):
    def test_event_log_retains_only_max_events(self) -> None:
        log = EventLog(config=EventLogConfig(max_events=2))
        log.emit("runtime", "start", step=0)
        log.emit("step", "one", step=1)
        log.emit("step", "two", step=2)

        self.assertEqual([event.step for event in log.events], [1, 2])
        self.assertEqual(log.stats()["retained_events"], 2)
        self.assertEqual(log.stats()["dropped_events"], 1)
        self.assertEqual(log.stats()["total_events"], 3)
        self.assertEqual(log.stats()["max_events"], 2)
        self.assertEqual(log.timeline()[0], "[step=1] step: one")


class RuntimeBlackboardTests(unittest.TestCase):
    def _intent(self, step: int, *, resource: str = "optimizer.learning_rate") -> RuntimeAgentIntent:
        decision = AgentDecision(
            action="adjust_learning_rate",
            reason=f"step {step}",
            payload={"learning_rate": 0.1 / max(step, 1)},
        )
        return RuntimeAgentIntent(
            agent=object(),
            agent_name=f"agent-{step}",
            action=decision.action,
            reason=decision.reason,
            payload=dict(decision.payload),
            step=step,
            decision=decision,
            priority=0.7,
            resource=resource,
        )

    def test_blackboard_evicts_old_intents_and_conflicts(self) -> None:
        blackboard = RuntimeBlackboard(max_intents=2, max_conflicts=1)
        first = self._intent(1)
        second = self._intent(2)
        third = self._intent(3)
        blackboard.publish(first)
        blackboard.publish(second)
        blackboard.publish(third)

        self.assertEqual([intent.step for intent in blackboard.intents], [2, 3])
        self.assertEqual(blackboard.intents_for_step(1), [])
        self.assertEqual([intent.step for intent in blackboard.intents_for_resource("optimizer.learning_rate")], [2, 3])

        blackboard.record_conflict(RuntimeConflict(step=2, resource=second.resource, selected=second, blocked=[first]))
        blackboard.record_conflict(RuntimeConflict(step=3, resource=third.resource, selected=third, blocked=[second]))

        self.assertEqual([conflict.step for conflict in blackboard.conflicts], [3])
        self.assertEqual(blackboard.current_view(3)["conflict_count"], 1)
        self.assertEqual(blackboard.to_dict()["max_intents"], 2)


class CoordinationStrategyTests(unittest.TestCase):
    def _intent(self, name: str, lr: float, priority: float) -> RuntimeAgentIntent:
        decision = AgentDecision(
            action="adjust_learning_rate",
            reason=f"{name} proposes lr",
            payload={"learning_rate": lr},
        )
        return RuntimeAgentIntent(
            agent=object(),
            agent_name=name,
            action=decision.action,
            reason=decision.reason,
            payload=dict(decision.payload),
            step=1,
            decision=decision,
            priority=priority,
            resource="optimizer.learning_rate",
        )

    def test_merge_respects_highest_agent_min_lr(self) -> None:
        low = self._intent("low-floor", 0.02, 1.0)
        low.min_lr = 0.01
        high = self._intent("high-floor", 0.03, 3.0)
        high.min_lr = 0.04

        result = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()).coordinate([low, high])

        assert result.selected[0].payload["learning_rate"] == 0.04
        assert result.selected[0].min_lr == 0.04

    def test_merge_same_action_strategy_combines_learning_rate_intents(self) -> None:
        low = self._intent("low-priority", 0.1, 1.0)
        high = self._intent("high-priority", 0.2, 3.0)
        result = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()).coordinate([low, high])

        self.assertEqual(len(result.selected), 1)
        self.assertEqual(len(result.merged), 1)
        self.assertAlmostEqual(result.selected[0].payload["learning_rate"], 0.175)
        self.assertIn("low-priority+high-priority", result.selected[0].agent_name)
        self.assertEqual(result.conflicts[0].blocked, [low, high])

    def test_defer_low_priority_strategy_returns_deferred_intents(self) -> None:
        low = self._intent("low-priority", 0.1, 1.0)
        high = self._intent("high-priority", 0.2, 3.0)
        result = RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.5)).coordinate([low, high])

        self.assertEqual(result.selected, [high])
        self.assertEqual(result.deferred, [low])
        self.assertEqual(result.conflicts[0].blocked, [low])


class StateTests(unittest.TestCase):
    def test_state_records_numeric_history_and_aggregates_queries(self) -> None:
        state = TrainingState()
        for step, loss in enumerate([1.0, 0.8, 0.5], start=1):
            state.step = step
            state.metrics["loss"] = loss
            state.optimization["learning_rate"] = 0.1 / step
            state.runtime["model_dtype"] = "float32"
            state.record_history()

        self.assertEqual(state.query("loss"), 0.5)
        self.assertAlmostEqual(state.query("metrics.loss", aggregation="sliding_mean", window=2), 0.65)
        self.assertAlmostEqual(state.query("loss", aggregation="trend", window=3), -0.25)
        self.assertAlmostEqual(state.query("learning_rate", aggregation="delta", window=2), -0.1 / 6)
        self.assertEqual(state.query("runtime.model_dtype", aggregation="last"), None)
        self.assertIn("metrics.loss", state.to_dict()["history"])

    def test_state_history_config_limits_layers_and_retention(self) -> None:
        state = TrainingState(
            history_config=StateHistoryConfig(
                layers={"metrics"},
                include_scalars=False,
                max_points=2,
            )
        )
        for step, loss in enumerate([1.0, 0.8, 0.6], start=1):
            state.step = step
            state.metrics["loss"] = loss
            state.optimization["learning_rate"] = 0.1 / step
            state.learning_rate = 0.1 / step
            state.record_history()

        self.assertEqual(state.history["metrics.loss"], [(2, 0.8), (3, 0.6)])
        self.assertNotIn("optimization.learning_rate", state.history)
        self.assertNotIn("learning_rate", state.history)
        self.assertAlmostEqual(state.query("loss", aggregation="delta"), -0.2)


class AgentTests(unittest.TestCase):
    def test_adaptive_agent_reduces_learning_rate_on_plateau(self) -> None:
        losses = iter([1.0, 0.99999, 0.99998, 0.99997, 0.99996, 0.99995])
        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": next(losses)}}

        runtime = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=6),
            intervention_policy=InterventionPolicy.learning_rate(),
        )
        result = runtime.run(agents=[AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=0.01)])
        self.assertLess(result.graph.get("optimizer").config["learning_rate"], 0.1)

    def test_switch_optimizer_agent_mutates_optimizer_node(self) -> None:
        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"name": "sgd", "learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        runtime = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=1),
            intervention_policy=optimizer_switch_policy(),
        )
        result = runtime.run(agents=[SwitchOptimizerAgent("adamw", trigger_loss=0.5, learning_rate=0.01)])
        self.assertEqual(result.graph.get("optimizer").config["name"], "adamw")
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.01)
        self.assertEqual(result.state.query("optimizer_name"), "adamw")

    def test_async_agent_decision_applies_without_blocking_step_loop(self) -> None:
        class SlowLRAgent:
            name = "slow-lr-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                time.sleep(0.08)
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="background decision",
                    payload={"learning_rate": 0.025},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            time.sleep(0.01)
            return {"metrics": {"loss": 1.0}}

        started = time.perf_counter()
        result = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=3),
            intervention_policy=InterventionPolicy.learning_rate(),
            async_agent_config=AsyncAgentConfig(decision_interval=1),
        ).run(agents=[SlowLRAgent()])
        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.2)
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.025)
        timeline = "\n".join(result.events.timeline())
        self.assertIn("agent_async_state", timeline)
        self.assertIn("agent_async_decision", timeline)

    def test_runtime_coordinator_blocks_same_resource_conflicts(self) -> None:
        class LRAgent:
            def __init__(self, name, learning_rate):
                self.name = name
                self.learning_rate = learning_rate

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if state.step != 1:
                    return None
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason=f"{self.name} wants lr",
                    payload={"learning_rate": self.learning_rate},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=1),
            intervention_policy=InterventionPolicy.learning_rate(),
        ).run(
            agents=[LRAgent("first-lr-agent", 0.05), LRAgent("second-lr-agent", 0.01)]
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.05)
        self.assertGreaterEqual(result.state.query("runtime_coordination")["conflict_count"], 1)
        timeline = "\n".join(result.events.timeline())
        self.assertIn("agent_conflict", timeline)
        self.assertIn("agent_conflict_blocked", timeline)

    def test_runtime_coordinator_allows_distinct_resources(self) -> None:
        class LRAgent:
            name = "lr-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if state.step != 1:
                    return None
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="set lr",
                    payload={"learning_rate": 0.05},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

        class MemoryLikeAgent:
            name = "memory-like-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if state.step != 1:
                    return None
                return AgentDecision(action="persist_memory", reason="record")

            def apply(self, graph, runtime, decision):
                runtime.set_diagnostic("memory_like_persisted", True)

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=1),
            intervention_policy=InterventionPolicy.learning_rate(),
        ).run(
            agents=[LRAgent(), MemoryLikeAgent()]
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.05)
        self.assertEqual(result.state.query("memory_like_persisted"), True)
        self.assertEqual(result.state.query("runtime_coordination")["conflict_count"], 0)
        self.assertIn("agent_intent", "\n".join(result.events.timeline()))

    def test_agents_can_avoid_conflict_by_reading_runtime_blackboard(self) -> None:
        class FirstLRAgent:
            name = "first-blackboard-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                if state.step != 1:
                    return None
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="claim lr resource",
                    payload={"learning_rate": 0.05},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

        class CooperativeLRAgent:
            name = "cooperative-blackboard-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                blackboard = state.query("runtime_blackboard") or {}
                if "optimizer.learning_rate" in blackboard.get("resources", []):
                    return None
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="fallback lr resource",
                    payload={"learning_rate": 0.01},
                )

            def apply(self, graph, runtime, decision):
                runtime.set_learning_rate(decision.payload["learning_rate"])

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=1),
            intervention_policy=InterventionPolicy.learning_rate(),
        ).run(
            agents=[FirstLRAgent(), CooperativeLRAgent()]
        )
        blackboard = result.state.query("runtime_blackboard")
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.05)
        self.assertIn("optimizer.learning_rate", blackboard["resources"])
        self.assertEqual(result.state.query("runtime_coordination")["conflict_count"], 0)

    def test_runtime_isolates_agent_decision_errors(self) -> None:
        class BrokenDecideAgent:
            name = "broken-decide-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                raise RuntimeError("decision boom")

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = Runtime(step_fn=step_fn, graph=graph, goal=Goal(max_steps=2)).run(agents=[BrokenDecideAgent()])
        self.assertEqual(result.state.status, "max_steps_reached")
        self.assertEqual(result.state.query("agent_errors")[0]["agent"], "broken-decide-agent")
        self.assertIn("agent_error", "\n".join(result.events.timeline()))

    def test_runtime_isolates_agent_apply_errors(self) -> None:
        class BrokenApplyAgent:
            name = "broken-apply-agent"

            def observe(self, state):
                return None

            def decide(self, graph, state):
                return AgentDecision(action="adjust_learning_rate", reason="test", payload={"learning_rate": 0.01})

            def apply(self, graph, runtime, decision):
                raise RuntimeError("apply boom")

        graph = Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = Runtime(
            step_fn=step_fn,
            graph=graph,
            goal=Goal(max_steps=1),
            intervention_policy=InterventionPolicy.learning_rate(),
        ).run(agents=[BrokenApplyAgent()])
        self.assertEqual(result.state.status, "max_steps_reached")
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.1)
        self.assertEqual(result.state.query("agent_errors")[0]["phase"], "apply")

    def test_experiment_builds_agent_plan_before_run(self) -> None:
        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        exp = (
            Experiment("agent-plan-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=1)
            .agent(AdaptiveLRAgent())
            .agent(MemoryAgent())
            .runtime(step_fn)
        )
        result = exp.run()
        self.assertIsInstance(exp.plan_bundle, AgentPlanBundle)
        self.assertEqual(result.agent_plan["goal"]["primary_metric"], "loss")
        self.assertEqual(result.agent_plan["plans"][0]["agent"], "adaptive-lr-agent")
        self.assertIn("adjust_learning_rate", result.agent_plan["plans"][0]["actions"])
        self.assertIsInstance(exp.plan_bundle.proposals[0], AgentProposal)
        self.assertEqual(result.agent_plan["proposals"][0]["action"], "persist_memory")
        self.assertGreater(
            result.agent_plan["proposals"][0]["priority"],
            result.agent_plan["proposals"][1]["priority"],
        )
        self.assertEqual(result.graph.get("agent_plan").kind, "agent_plan")
        self.assertEqual(result.graph.get("agent_plan").config["proposals"][0]["risk"], "low")
        self.assertIn("agent plan prepared", "\n".join(result.events.timeline()))

    def test_agent_plan_marks_supervisor_proposal_review_state(self) -> None:
        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("proposal-review-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=1)
            .agent(SwitchOptimizerAgent("adamw", trigger_loss=0.5, learning_rate=0.01))
            .interventions(optimizer_switch_policy())
            .supervisor(HumanSupervisor(auto_approve={"persist_memory"}))
            .runtime(step_fn)
            .run()
        )
        proposal = result.agent_plan["proposals"][0]
        self.assertEqual(proposal["action"], "switch_optimizer")
        self.assertEqual(proposal["risk"], "high")
        self.assertEqual(proposal["approval_required"], True)
        self.assertEqual(proposal["approved"], False)
        self.assertEqual(result.graph.get("optimizer").config["name"], "sgd")
        self.assertIn("supervisor blocked switch-optimizer-agent:switch_optimizer", "\n".join(result.events.timeline()))

    def test_agent_plan_records_coordination_conflicts(self) -> None:
        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("agent-coordination-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=1)
            .agent(SwitchOptimizerAgent("adamw", trigger_loss=0.5, learning_rate=0.01))
            .agent(SwitchOptimizerAgent("adam", trigger_loss=0.5, learning_rate=0.02))
            .runtime(step_fn)
            .run()
        )
        coordination = result.agent_plan["coordination"]
        self.assertEqual(coordination["conflict_count"], 1)
        conflict = coordination["conflicts"][0]
        self.assertEqual(conflict["resource"], "optimizer")
        self.assertEqual(len(conflict["candidates"]), 2)
        self.assertEqual(conflict["selected"]["action"], "switch_optimizer")
        self.assertEqual(result.graph.get("agent_plan").config["coordination"]["conflict_count"], 1)

    def test_llm_advisor_agent_adjusts_learning_rate_with_fake_client(self) -> None:
        class FakeLLMClient:
            def complete_json(self, messages, *, temperature=0.0):
                return {
                    "action": "adjust_learning_rate",
                    "learning_rate": 0.025,
                    "reason": "loss is still high",
                }

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("llm-advisor-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=1)
            .interventions(InterventionPolicy.learning_rate())
            .agent(LLMAdvisorAgent(client=FakeLLMClient()))
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.025)
        self.assertIn("llm-advisor-agent executed adjust_learning_rate", "\n".join(result.events.timeline()))

    def test_llm_advisor_agent_rejects_unknown_actions(self) -> None:
        class FakeLLMClient:
            def complete_json(self, messages, *, temperature=0.0):
                return {"action": "delete_checkpoints", "reason": "not allowed"}

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("llm-advisor-reject-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=1)
            .agent(LLMAdvisorAgent(client=FakeLLMClient()))
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.1)
        self.assertNotIn("delete_checkpoints", "\n".join(result.events.timeline()))

    def test_intervention_policy_blocks_learning_rate_budget(self) -> None:
        class CyclingLLMClient:
            def __init__(self) -> None:
                self.calls = 0

            def complete_json(self, messages, *, temperature=0.0):
                self.calls += 1
                return {
                    "action": "adjust_learning_rate",
                    "learning_rate": 0.05 / float(self.calls),
                    "reason": "scheduled lr adjustment",
                }

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("intervention-budget-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-4, max_lr=1.0))
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
            .agent(LLMAdvisorAgent(client=CyclingLLMClient()))
            .runtime(step_fn)
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.05)
        self.assertEqual(result.state.query("intervention_counts"), {"adjust_learning_rate": 1})
        self.assertIn("intervention governor blocked llm-advisor-agent:adjust_learning_rate", timeline)
        self.assertEqual(result.graph.get("intervention_policy").kind, "intervention_policy")

    def test_intervention_policy_blocks_large_learning_rate_jump(self) -> None:
        class JumpLLMClient:
            def complete_json(self, messages, *, temperature=0.0):
                return {
                    "action": "adjust_learning_rate",
                    "learning_rate": 1.0,
                    "reason": "large jump",
                }

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0}}

        result = (
            Experiment("intervention-jump-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .interventions(InterventionPolicy.learning_rate(max_relative_change=0.2, min_lr=1e-4, max_lr=1.0))
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=1)
            .agent(LLMAdvisorAgent(client=JumpLLMClient()))
            .runtime(step_fn)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.1)
        self.assertEqual(result.state.query("intervention_counts"), {})
        self.assertIn("max relative change", result.state.query("intervention_blocked_reason"))

    def test_agent_sandbox_previews_actions_without_mutating_graph(self) -> None:
        exp = (
            Experiment("sandbox-preview-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .interventions(InterventionPolicy.learning_rate())
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=4)
            .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.01))
        )
        result = exp.run_sandbox(
            [
                {"step": 1, "status": "running", "metrics": {"loss": 1.0}, "learning_rate": 0.1},
                {"step": 2, "status": "running", "metrics": {"loss": 0.995}, "learning_rate": 0.1},
            ]
        )
        self.assertEqual(len(result.actions), 1)
        self.assertTrue(result.actions[0].allowed)
        self.assertEqual(result.actions[0].action, "adjust_learning_rate")
        self.assertEqual(exp.graph.get("optimizer").config["learning_rate"], 0.1)
        self.assertIn("would execute adjust_learning_rate", "\n".join(result.events.timeline()))

    def test_agent_sandbox_applies_intervention_policy_preview(self) -> None:
        class JumpLLMClient:
            def complete_json(self, messages, *, temperature=0.0):
                return {"action": "adjust_learning_rate", "learning_rate": 1.0, "reason": "large jump"}

        exp = (
            Experiment("sandbox-governor-test")
            .model("scalar_model", value=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .interventions(InterventionPolicy.learning_rate(max_relative_change=0.2))
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=1)
            .agent(LLMAdvisorAgent(client=JumpLLMClient()))
        )
        result = exp.run_sandbox(
            [{"step": 1, "status": "running", "metrics": {"loss": 1.0}, "learning_rate": 0.1}],
            clone_factories={JumpLLMClient: lambda client: JumpLLMClient()},
        )
        self.assertEqual(len(result.actions), 1)
        self.assertFalse(result.actions[0].allowed)
        self.assertEqual(result.actions[0].blocked_by, "intervention_policy")
        self.assertIn("max relative change", result.actions[0].blocked_reason)
