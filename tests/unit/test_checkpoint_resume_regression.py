"""Regression tests for checkpoint resume (fixed 2026-08-30).

Root causes these tests pin down:
1. ``ResumeConfig.latest_step_from`` read a flat top-level ``step`` key while
   real checkpoints store it under ``["state"]["step"]`` -> always 0 -> resume
   silently skipped.
2. ``TrainingLoop`` hardcoded ``range(1, max_steps + 1)`` and rebuilt state,
   discarding restored step / best_metric / graph even when restore ran.

These tests assert *process* (step_fn call counts), not just final state,
because final state coincidentally matches whether or not resume worked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from wetrain import AgentDecision, BaseAgent, Experiment, RollbackPolicy
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.runtime import Runtime
from wetrain.core.state import TrainingState
from wetrain.memory.checkpoint import CheckpointManager, ResumeConfig
from wetrain.orchestration.coordination import DeferLowPriorityStrategy, PriorityWinsStrategy, RuntimeAgentCoordinator


def _samples() -> list[tuple[float, float]]:
    return [(x / 10, 0.5 * x / 10 + 1.0) for x in range(-20, 21)]


def _counting_step_fn(samples: list[tuple[float, float]], counter: dict) -> object:
    def training_step(ctx):
        counter["calls"] += 1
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


def _build(name: str, artifacts: Path, max_steps: int, counter: dict) -> Experiment:
    samples = _samples()
    return (
        Experiment(name)
        .artifacts(artifacts)
        .dataset("toy", samples=samples)
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=max_steps)
        .runtime(_counting_step_fn(samples, counter))
    )


class TestResumeEndToEnd:
    def test_resume_skips_completed_steps(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        first = _build("r", tmp_path, 20, counter)
        first.run()
        assert counter["calls"] == 20

        counter["calls"] = 0
        second = _build("r", tmp_path, 40, counter)
        result = second.resume(enabled=True).run()
        # Resume from step 20 with max_steps=40 must execute exactly 20 more
        # steps -- not 40 (which would mean it silently retrained from scratch).
        assert counter["calls"] == 20
        assert result.state.step == 40
        assert result.state.status == "max_steps_reached"

    def test_resume_restores_graph_weights(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        first = _build("r", tmp_path, 10, counter)
        first_result = first.run()
        weight_at_checkpoint = first_result.graph.get("linear_model").config["weight"]
        assert weight_at_checkpoint != 0.0

        counter["calls"] = 0
        second = _build("r", tmp_path, 11, counter)
        # Resume runs exactly one more step from the restored weights; if the
        # graph were not restored, the weight would restart from 0.0.
        result = second.resume(enabled=True).run()
        final_weight = result.graph.get("linear_model").config["weight"]
        assert math.isclose(final_weight, weight_at_checkpoint, rel_tol=0.35)
        # A single SGD step moves the weight only slightly; a full restart from
        # 0.0 would land far away.
        assert abs(final_weight - weight_at_checkpoint) < abs(weight_at_checkpoint) * 0.35

    def test_resume_continues_history_and_best(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        first = _build("r", tmp_path, 15, counter)
        first_result = first.run()
        best_after_first = first_result.state.best_metric

        counter["calls"] = 0
        second = _build("r", tmp_path, 30, counter)
        result = second.resume(enabled=True).run()
        assert len(result.state.history.get("loss", [])) == 30
        assert result.state.best_metric is not None
        assert result.state.best_metric <= best_after_first + 1e-12

    def test_resume_emits_resumed_event(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        _build("r", tmp_path, 5, counter).run()

        counter["calls"] = 0
        result = _build("r", tmp_path, 10, counter).resume(enabled=True).run()
        resumed_events = [e for e in result.events.events if "resumed" in e.message]
        assert resumed_events, "expected a 'training resumed from checkpoint' timeline event"

    def test_first_run_without_checkpoints_is_untouched(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        result = _build("r", tmp_path, 6, counter).resume(enabled=True).run()
        assert counter["calls"] == 6
        assert result.state.step == 6

    def test_multi_round_resume_soak(self, tmp_path: Path) -> None:
        """Resume twice in a row: 10 -> 20 -> 30, each leg executes exactly 10 steps."""
        counter = {"calls": 0}
        _build("r", tmp_path, 10, counter).run()
        assert counter["calls"] == 10

        counter["calls"] = 0
        mid = _build("r", tmp_path, 20, counter).resume(enabled=True).run()
        assert counter["calls"] == 10
        assert mid.state.step == 20

        counter["calls"] = 0
        final = _build("r", tmp_path, 30, counter).resume(enabled=True).run()
        assert counter["calls"] == 10
        assert final.state.step == 30
        assert final.state.status == "max_steps_reached"

    def test_resume_raises_when_checkpoint_file_missing(self, tmp_path: Path) -> None:
        counter = {"calls": 0}
        _build("r", tmp_path, 5, counter).run()
        ckpt_path = tmp_path / "r" / "checkpoints" / "step-00005.json"
        assert ckpt_path.exists()
        ckpt_path.unlink()
        with pytest.raises(ValueError, match="Resume failed"):
            _build("r", tmp_path, 10, counter).resume(enabled=True, from_step=5).run()


class TestLatestStepFromFormats:
    def test_reads_nested_state_step_from_real_checkpoint(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        # Real payload shape produced by _RuntimeCore.snapshot().
        mgr.save(20, {"experiment": "r", "graph": {}, "state": {"step": 20}})
        assert ResumeConfig(enabled=True).latest_step_from(mgr) == 20

    def test_reads_flat_step_for_backcompat(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(10, {"step": 10, "status": "running"})
        assert ResumeConfig(enabled=True).latest_step_from(mgr) == 10

    def test_payload_without_step_rejects_fresh_run(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(1, {"experiment": "r", "state": {}})
        with pytest.raises(ValueError, match="checkpoint step is missing"):
            ResumeConfig(enabled=True).latest_step_from(mgr)


class TestRestoreFromPayload:
    def _runtime(self, agent_coordinator: RuntimeAgentCoordinator | None = None) -> Runtime:
        graph = Graph()
        graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))
        return Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
            graph=graph,
            goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=5),
            agent_coordinator=agent_coordinator or RuntimeAgentCoordinator(),
        )

    def test_snapshot_records_behavior_affecting_coordination_configuration(self) -> None:
        coordinator = RuntimeAgentCoordinator(
            strategy=DeferLowPriorityStrategy(min_priority=0.65),
            action_priorities={"adjust_learning_rate": 0.75},
            resource_by_action={"adjust_learning_rate": "optimizer.rate"},
        )
        payload = self._runtime(coordinator).snapshot()

        coordination = payload["coordination_state"]
        assert coordination["schema_version"] == 1
        assert coordination["strategy"]["class"].endswith(".DeferLowPriorityStrategy")
        assert coordination["strategy"]["config"] == {"min_priority": 0.65}
        assert coordination["action_priorities"]["adjust_learning_rate"] == 0.75
        assert coordination["resource_by_action"]["adjust_learning_rate"] == "optimizer.rate"

    def test_matching_non_default_coordination_configuration_resumes(self) -> None:
        coordinator = RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65))
        payload = self._runtime(coordinator).snapshot()
        restored = self._runtime(RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65)))

        assert restored.restore_from_payload(payload) is True

    def test_present_but_null_coordination_configuration_is_not_treated_as_legacy(self) -> None:
        payload = self._runtime().snapshot()
        payload["coordination_state"] = None

        with pytest.raises(ValueError, match="coordination_state must be an object"):
            self._runtime().restore_from_payload(payload)

    @pytest.mark.parametrize(
        "changed_coordinator",
        [
            RuntimeAgentCoordinator(action_priorities={"adjust_learning_rate": 0.8}),
            RuntimeAgentCoordinator(resource_by_action={"adjust_learning_rate": "optimizer.rate"}),
        ],
        ids=["priority-map", "resource-map"],
    )
    def test_coordination_map_drift_fails_before_runtime_mutation(
        self, changed_coordinator: RuntimeAgentCoordinator
    ) -> None:
        source = self._runtime()
        payload = source.snapshot()
        restored = self._runtime(changed_coordinator)
        before_graph = restored.graph.snapshot()
        before_timeline = restored.state.timeline_id

        with pytest.raises(ValueError, match="RuntimeAgentCoordinator configuration does not match"):
            restored.restore_from_payload(payload)

        assert restored.graph.snapshot() == before_graph
        assert restored.state.step == 0
        assert restored.state.timeline_id == before_timeline

    def test_legacy_plan_can_prove_builtin_coordination_configuration(self) -> None:
        coordinator = RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65))
        payload = self._runtime(coordinator).snapshot()
        payload.pop("coordination_state")
        payload["graph"]["agent_plan"] = {
            "kind": "agent_plan",
            "config": {"coordination": {
                "strategy": "DeferLowPriorityStrategy",
                "strategy_config": {"min_priority": 0.65},
            }},
            "dependencies": [],
            "dependents": [],
        }

        restored = self._runtime(RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65)))
        assert restored.restore_from_payload(payload) is True

    def test_legacy_plan_with_missing_or_different_threshold_fails_closed(self) -> None:
        source = self._runtime(RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65)))
        payload = source.snapshot()
        payload.pop("coordination_state")
        payload["graph"]["agent_plan"] = {
            "kind": "agent_plan",
            "config": {"coordination": {"strategy": "DeferLowPriorityStrategy"}},
            "dependencies": [],
            "dependents": [],
        }
        restored = self._runtime(RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.65)))

        with pytest.raises(ValueError, match="strategy configuration is missing"):
            restored.restore_from_payload(payload)
        assert restored.state.step == 0

    def test_custom_strategy_must_declare_checkpoint_configuration(self) -> None:
        class OpaqueStrategy(PriorityWinsStrategy):
            def checkpoint_config(self) -> dict | None:
                return None

        runtime = self._runtime(RuntimeAgentCoordinator(strategy=OpaqueStrategy()))
        with pytest.raises(ValueError, match="must return a JSON-native dictionary"):
            runtime.snapshot()

    def test_custom_strategy_static_configuration_round_trips(self) -> None:
        class VersionedStrategy(PriorityWinsStrategy):
            def __init__(self, revision: int) -> None:
                self.revision = revision

            def checkpoint_config(self) -> dict[str, int]:
                return {"revision": self.revision}

        source = self._runtime(RuntimeAgentCoordinator(strategy=VersionedStrategy(2)))
        payload = source.snapshot()
        restored = self._runtime(RuntimeAgentCoordinator(strategy=VersionedStrategy(2)))

        assert restored.restore_from_payload(payload) is True

        drifted = self._runtime(RuntimeAgentCoordinator(strategy=VersionedStrategy(3)))
        with pytest.raises(ValueError, match="RuntimeAgentCoordinator configuration does not match"):
            drifted.restore_from_payload(payload)

    def test_restores_state_and_graph_and_sets_resumed(self) -> None:
        runtime = self._runtime()
        payload = {
            "experiment": "r",
            "state": {"step": 7, "epoch": 2, "best_metric": 0.5, "learning_rate": 0.01, "metrics": {"loss": 0.5}},
            "graph": {
                "optimizer": {
                    "kind": "optimizer",
                    "config": {"learning_rate": 0.02},
                    "dependencies": [],
                    "dependents": [],
                }
            },
        }
        assert runtime.restore_from_payload(payload) is True
        assert runtime.state.step == 7
        assert runtime.state.best_metric == 0.5
        assert runtime.resumed is True
        assert runtime.graph.get("optimizer").config["learning_rate"] == 0.02

    def test_missing_state_section_returns_false(self) -> None:
        runtime = self._runtime()
        assert runtime.restore_from_payload({"experiment": "r", "graph": {}}) is False

    def test_training_loop_consumes_resumed_flag_once(self) -> None:
        runtime = self._runtime()
        runtime.restore_from_payload({"state": {"step": 3, "metrics": {"loss": 1.0}}})
        calls = {"n": 0}

        def step(ctx):
            calls["n"] += 1
            return {"metrics": {"loss": 0.1}}

        runtime.step_fn = step
        result = runtime.run()
        # max_steps=5, resumed from step 3 -> steps 4 and 5 only.
        assert calls["n"] == 2
        assert result.state.step == 5
        # Flag is consumed: a second run starts over from step 0.
        calls["n"] = 0
        runtime.state = TrainingState()
        runtime.run()
        assert calls["n"] == 5

    def test_active_rollback_watch_survives_json_checkpoint_and_restores_agent_feedback(self) -> None:
        class RecordingAgent(BaseAgent):
            name = "rollback-agent"

            def __init__(self) -> None:
                self.outcomes = []

            def reflect(self, outcome) -> None:
                self.outcomes.append(outcome)

        policy = RollbackPolicy(window_steps=2, magnitude_guard_factor=None)
        source_agent = RecordingAgent()
        source = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
            graph=Graph().add_node(
                GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})
            ),
            goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=5),
            rollback_policy=policy,
            agents=[source_agent],
            state=TrainingState(
                step=1,
                status="running",
                metrics={"loss": 1.0},
                optimization={"learning_rate": 0.1},
                learning_rate=0.1,
            ),
        )
        decision = AgentDecision(
            action="adjust_learning_rate",
            reason="probe the higher rate",
            payload={"learning_rate": 0.5},
        )
        rollback_snapshot = source.rollback_guard.snapshot_before(decision, source.graph, source.state)
        source.mutations.set_learning_rate(0.5)
        source.rollback_guard.track(
            source_agent,
            decision,
            source.graph,
            source.state,
            source.goal,
            source.event_log,
            snapshot=rollback_snapshot,
        )
        checkpoint = json.loads(json.dumps(source.snapshot()))

        restored_agent = RecordingAgent()
        restored = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 2.0}},
            graph=Graph().add_node(
                GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.01})
            ),
            goal=source.goal,
            rollback_policy=RollbackPolicy(window_steps=2, magnitude_guard_factor=None),
            agents=[restored_agent],
        )
        assert restored.restore_from_payload(checkpoint)
        assert len(restored.rollback_guard.pending) == 1
        pending = restored.rollback_guard.pending[0]
        assert pending.agent is restored_agent
        assert pending.timeline_id == restored.state.timeline_id
        assert pending.snapshot.graph.get("optimizer").config["learning_rate"] == 0.1
        assert restored.state.diagnostics["pending_rollbacks"] == 1

        restored.state.step = pending.deadline_step
        restored.state.metrics["loss"] = 2.0
        rolled_back = restored.rollback_guard.review(
            restored.graph,
            restored.state,
            restored.goal,
            restored.mutations,
            restored.event_log,
        )

        assert rolled_back is True
        assert restored.graph.get("optimizer").config["learning_rate"] == 0.1
        assert len(restored_agent.outcomes) == 1
        assert restored_agent.outcomes[0].rolled_back is True

    def test_rollback_watch_policy_drift_fails_before_runtime_mutation(self) -> None:
        class NamedAgent(BaseAgent):
            name = "rollback-agent"

        agent = NamedAgent()
        source = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
            graph=Graph().add_node(
                GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})
            ),
            goal=Goal(primary_metric="loss", direction="min", max_steps=5),
            rollback_policy=RollbackPolicy(window_steps=2, magnitude_guard_factor=None),
            agents=[agent],
            state=TrainingState(step=1, status="running", metrics={"loss": 1.0}),
        )
        decision = AgentDecision("adjust_learning_rate", "probe", {"learning_rate": 0.5})
        snapshot = source.rollback_guard.snapshot_before(decision, source.graph, source.state)
        source.mutations.set_learning_rate(0.5)
        source.rollback_guard.track(
            agent,
            decision,
            source.graph,
            source.state,
            source.goal,
            source.event_log,
            snapshot=snapshot,
        )

        restored = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
            graph=Graph().add_node(
                GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.01})
            ),
            goal=source.goal,
            rollback_policy=RollbackPolicy(window_steps=3, magnitude_guard_factor=None),
            agents=[NamedAgent()],
        )
        before_graph = restored.graph.snapshot()
        before_timeline = restored.state.timeline_id
        with pytest.raises(ValueError, match="RollbackPolicy does not match"):
            restored.restore_from_payload(source.snapshot())

        assert restored.graph.snapshot() == before_graph
        assert restored.state.step == 0
        assert restored.state.timeline_id == before_timeline
        assert restored.rollback_guard.pending == []
