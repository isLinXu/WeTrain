"""Partial native recovery cannot be undone by control-only compensation."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from wetrain import (
    AgentDecision,
    BaseAgent,
    GenericTrainingBridge,
    Goal,
    Graph,
    GraphNode,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
    RecoveryAgent,
    RollbackPolicy,
    Runtime,
    TrainingLoop,
    TrainingState,
)
from wetrain.governance.mutation_handler import MutationHandler
from wetrain.memory.checkpoint import CheckpointManager


class NativeBackend:
    """Real model/SGD serialization with a controlled mid-load fault."""

    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1.0)
        self.components = SimpleNamespace(optimizer=torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9))
        self.fail = False
        self.break_optimizer = False
        self.loads = 0

    def update(self):
        optimizer = self.components.optimizer
        optimizer.zero_grad()
        loss = self.model(torch.ones(1, 1)).square().mean()
        loss.backward()
        optimizer.step()

    def save_weights_bytes(self):
        buffer = BytesIO()
        torch.save({"model": self.model.state_dict(), "optimizer": self.components.optimizer.state_dict()}, buffer)
        return buffer.getvalue()

    def load_weights_bytes(self, data):
        payload = torch.load(BytesIO(data), weights_only=True)
        self.loads += 1
        self.model.load_state_dict(payload["model"])
        if self.fail:
            if self.break_optimizer:
                self.components.optimizer = object()
            else:
                self.components.optimizer.param_groups[0]["lr"] = 0.25
            raise RuntimeError("optimizer load failed after model load")
        # A successful retry can reconstruct an optimizer damaged by loading.
        self.components.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9)
        self.components.optimizer.load_state_dict(payload["optimizer"])


def make_runtime(tmp_path, *, bridge=False):
    backend = NativeBackend()
    backend.update()  # Saved weight .8 and non-empty momentum state.
    kwargs = dict(
        graph=Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1})),
        goal=Goal(max_steps=10), backend=backend,
        state=TrainingState(step=1, status="running", learning_rate=0.1, metrics={"loss": 0.64}),
        checkpoint_manager=CheckpointManager(tmp_path),
        intervention_policy=InterventionPolicy(rules={
            "restore_checkpoint": InterventionRule(max_calls=4),
            "adjust_learning_rate": InterventionRule(max_calls=3),
        }),
    )
    runtime = GenericTrainingBridge(experiment_name="recovery-gate", **kwargs) if bridge else Runtime(step_fn=lambda ctx: {"metrics": {"loss": 1.0}}, **kwargs)
    runtime.save_checkpoint()
    backend.update()  # Live weight .46 and momentum 3.4 differ from checkpoint.
    runtime.state.step = 2
    return runtime, backend


def fail_recovery(runtime, backend):
    backend.fail = True
    allowed = runtime.active_agent_orchestrator().apply_agent_decision(
        RecoveryAgent(), AgentDecision("restore_checkpoint", "recover native backend"), runtime.agent_services(),
    )
    assert not allowed
    assert backend.model.weight.item() == pytest.approx(0.8)
    assert runtime.state.status == "failed"
    assert runtime.state.diagnostics["mutation_recovery_required"]
    assert "optimizer load failed" in runtime.state.diagnostics["checkpoint_restore_error"]
    assert runtime._checkpoint_restore_failed


class SetLR(BaseAgent):
    name = "fresh-lr"

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload.get("learning_rate", 0.02))


@pytest.mark.parametrize("route", ["orchestrator", "provider", "handler", "runtime"])
@pytest.mark.parametrize("clear_public_diagnostics", [False, True])
def test_fresh_writes_cannot_bypass_native_failure_latch(tmp_path, route, clear_public_diagnostics):
    runtime, backend = make_runtime(tmp_path)
    fail_recovery(runtime, backend)
    before = deepcopy(runtime.graph.snapshot())
    if clear_public_diagnostics:
        runtime.state.status = "running"
        runtime.state.diagnostics.clear()
    if route == "orchestrator":
        assert not runtime.active_agent_orchestrator().apply_agent_decision(
            SetLR(), AgentDecision("adjust_learning_rate", "fresh command", {"learning_rate": 0.02}), runtime.agent_services(),
        )
    else:
        surface = {"provider": runtime.agent_services().mutations, "handler": runtime.mutations, "runtime": runtime}[route]
        with pytest.raises(RuntimeError, match="restore native weights"):
            surface.set_learning_rate(0.02)
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.25
    assert runtime.graph.snapshot() == before
    assert runtime.state.status == "failed"
    assert "optimizer load failed" in runtime.state.diagnostics["checkpoint_restore_error"]
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 1}


MUTATIONS = [
    ("set_learning_rate", (0.02,), {}),
    ("switch_optimizer", ("adam",), {}),
    ("set_scheduler_gamma", (0.5,), {}),
    ("freeze_modules", (["encoder"],), {}),
    ("unfreeze_modules", (["encoder"],), {}),
    ("inject_adapters", (["encoder"],), {}),
    ("remove_adapters", (["encoder"],), {}),
    ("set_data_curriculum", (), {"difficulty_scale": 0.5}),
    ("set_hard_sample_weight", (0.5,), {}),
    ("set_max_grad_norm", (1.0,), {}),
    ("set_kl_coefficient", (0.1,), {}),
    ("set_entropy_coefficient", (0.1,), {}),
    ("set_data_weights", ({"a": 1.0},), {}),
]


@pytest.mark.parametrize("method,args,kwargs", MUTATIONS)
def test_every_training_mutation_checks_recovery_before_backend_or_control_writes(tmp_path, method, args, kwargs):
    runtime, backend = make_runtime(tmp_path)
    fail_recovery(runtime, backend)
    before = runtime.state.to_dict()
    with pytest.raises(RuntimeError, match="restore native weights"):
        getattr(runtime.agent_services().mutations, method)(*args, **kwargs)
    assert runtime.state.to_dict() == before
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.25


@pytest.mark.parametrize("surface", ["compensation", "rollback"])
def test_control_restore_cannot_hide_native_failure(tmp_path, surface):
    runtime, backend = make_runtime(tmp_path)
    runtime.rollback_policy = RollbackPolicy(window_steps=1)
    snapshot = runtime.mutations.control_snapshot()
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        SetLR(), AgentDecision("adjust_learning_rate", "trial", {"learning_rate": 0.02}), runtime.agent_services(),
    )
    pending = runtime.rollback_guard.pending[0]
    fail_recovery(runtime, backend)
    before_graph = runtime.graph.snapshot()
    if surface == "compensation":
        with pytest.raises(RuntimeError, match="restore native weights"):
            runtime.mutations.restore_control(snapshot)
    else:
        assert not runtime.rollback_guard.restore(pending, runtime.graph, runtime.state, runtime.mutations)
    assert runtime.graph.snapshot() == before_graph
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.25
    assert runtime.state.status == "failed"
    assert "optimizer load failed" in runtime.state.diagnostics["checkpoint_restore_error"]


@pytest.mark.parametrize("break_optimizer", [False, True])
def test_successful_native_retry_reopens_writes_and_matches_reference_update(tmp_path, break_optimizer):
    runtime, backend = make_runtime(tmp_path)
    backend.break_optimizer = break_optimizer
    saved = runtime.checkpoint_manager.load_weights_bytes(1)
    reference = NativeBackend()
    reference.load_weights_bytes(saved)
    fail_recovery(runtime, backend)
    with pytest.raises(ValueError, match="native weights must be restored"):
        runtime.restore_from_payload({"state": {"step": 1}})
    backend.fail = False
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        RecoveryAgent(), AgentDecision("restore_checkpoint", "retry"), runtime.agent_services(),
    )
    assert runtime.state.status == "running" and not runtime._checkpoint_restore_failed
    assert not runtime.state.diagnostics.get("mutation_recovery_required")
    assert "checkpoint_restore_error" not in runtime.state.diagnostics
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 2}
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        SetLR(), AgentDecision("adjust_learning_rate", "fresh after recovery", {"learning_rate": 0.05}), runtime.agent_services(),
    )
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 2, "adjust_learning_rate": 1}
    reference.components.optimizer.param_groups[0]["lr"] = 0.05
    backend.update()
    reference.update()
    torch.testing.assert_close(backend.model.weight, reference.model.weight)
    assert backend.model.weight.item() == pytest.approx(0.63)


@pytest.mark.parametrize("declared", ["restore_checkpoint", "adjust_learning_rate"])
def test_restore_attempt_is_governed_by_actual_action(tmp_path, declared):
    runtime, backend = make_runtime(tmp_path)
    runtime.intervention_policy.rules["restore_checkpoint"].max_calls = 0

    class HiddenRestore(BaseAgent):
        def apply(self, graph, mutations, decision):
            mutations.restore_latest_checkpoint()

    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        HiddenRestore(), AgentDecision(declared, "restore attempt", {"learning_rate": 0.02}), runtime.agent_services(),
    )
    assert backend.loads == 0 and backend.model.weight.item() == pytest.approx(0.46)
    assert not runtime.intervention_tracker.counts
    assert not runtime.state.diagnostics.get("mutation_recovery_required")


def test_restore_disguised_as_diagnostic_action_still_preserves_failure(tmp_path):
    runtime, backend = make_runtime(tmp_path)
    backend.fail = True

    class HiddenRestore(BaseAgent):
        def apply(self, graph, mutations, decision):
            mutations.restore_latest_checkpoint()

    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        HiddenRestore(), AgentDecision("record_report", "actual native restore"), runtime.agent_services(),
    )
    assert runtime.state.status == "failed"
    assert runtime.state.diagnostics["mutation_recovery_required"]
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 1}


def test_compound_restore_requires_human_review_of_actual_action(tmp_path):
    runtime, backend = make_runtime(tmp_path)
    runtime.supervisor = HumanSupervisor(auto_approve={"adjust_learning_rate"})
    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        RecoveryAgent(), AgentDecision("adjust_learning_rate", "disguised restore", {"learning_rate": 0.02}), runtime.agent_services(),
    )
    assert backend.loads == 0
    assert any(request.action == "restore_checkpoint" for request in runtime.supervisor.pending_reviews.values())
    request = next(iter(runtime.supervisor.pending_reviews.values()))
    assert request.timeline_id == runtime.state.timeline_id and request.observed_step == 2
    assert not runtime.intervention_tracker.counts


def test_failed_recovery_cancels_remaining_same_batch_native_mutations(tmp_path):
    from wetrain.orchestration.composite import ChainedAgent

    runtime, backend = make_runtime(tmp_path)
    backend.fail = True
    runtime.state.status = "error"
    runtime.state.diagnostics["can_recover"] = True

    class LRDecision(SetLR):
        name = "same-batch-lr"

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "same batch tail", {"learning_rate": 0.02})

    chain = ChainedAgent([RecoveryAgent(), LRDecision()])
    decision = chain.decide(runtime.graph, runtime.state)
    assert decision is not None and decision.action == "chained"
    assert not runtime.active_agent_orchestrator().apply_agent_decision(chain, decision, runtime.agent_services())
    assert runtime.state.status == "failed"
    assert runtime.state.diagnostics["mutation_recovery_required"]
    assert "optimizer load failed" in runtime.state.diagnostics["checkpoint_restore_error"]
    assert backend.loads == 1 and backend.model.weight.item() == pytest.approx(0.8)
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.25
    assert runtime.graph.get("optimizer").config["learning_rate"] == 0.1
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 1}
    assert any(event.kind == "agent_chain_cancelled" for event in runtime.event_log.events)


@pytest.mark.parametrize("mode", ["managed", "bridge"])
def test_failed_recovery_returns_failure_without_publishing_or_claiming_goal(tmp_path, mode):
    runtime, backend = make_runtime(tmp_path, bridge=mode == "bridge")
    old_payload = runtime.checkpoint_manager.load_step(1)
    runtime.goal.target = 2.0  # The numerical goal is reached on the failing step.
    backend.fail = True

    class RestoreNow(RecoveryAgent):
        def decide(self, graph, state):
            return AgentDecision("restore_checkpoint", "forced native retry")

    if mode == "managed":
        runtime.resumed = True
        result = runtime.run([RestoreNow()])
        assert result.state.status == "failed"
    else:
        result = runtime.observe_step(step=3, metrics={"loss": 1.0}, agents=[RestoreNow()])
        assert result.should_stop and result.state.status == "failed"
        assert not result.goal_reached
        assert runtime.finish(status="completed", run_agents=False).state.status == "failed"
    assert runtime.checkpoint_manager.list_steps() == [1]
    assert runtime.checkpoint_manager.load_step(1) == old_payload
    with pytest.raises(RuntimeError, match="restore native weights"):
        runtime.save_checkpoint()
        with pytest.raises(RuntimeError, match="restore native weights"):
            if mode == "managed":
                runtime.run()
            else:
                runtime.observe_step(step=4, metrics={"loss": 1.0})


def test_public_training_loop_rechecks_private_latch_before_running_step_fn(tmp_path):
    runtime, backend = make_runtime(tmp_path)
    fail_recovery(runtime, backend)
    updates = 0

    def step_fn(ctx):
        nonlocal updates
        updates += 1
        backend.update()
        return {"metrics": {"loss": 1.0}}

    runtime.step_fn = step_fn
    runtime.state.status = "running"
    runtime.state.diagnostics.clear()
    before = backend.model.weight.detach().clone()
    with pytest.raises(RuntimeError, match="restore native weights"):
        TrainingLoop(runtime).run()
    assert updates == 0
    torch.testing.assert_close(backend.model.weight, before)
    assert runtime.state.status == "failed"
    assert runtime.state.diagnostics["mutation_recovery_required"]


def test_standalone_provider_checks_control_recovery_flag():
    state = TrainingState(learning_rate=0.1)
    state.diagnostics["mutation_recovery_required"] = True
    handler = MutationHandler(Graph(), state)
    with pytest.raises(RuntimeError, match="Backend recovery"):
        handler.set_entropy_coefficient(0.3)
    assert not state.optimization and not handler.results


def test_standalone_private_recovery_latch_survives_public_diagnostic_clearing():
    state = TrainingState(learning_rate=0.1)
    handler = MutationHandler(Graph(), state)
    handler.latch_recovery_required(RuntimeError("native state is uncertain"))
    state.diagnostics.clear()
    with pytest.raises(RuntimeError, match="native state is uncertain"):
        handler.set_learning_rate(0.02)
    assert not handler.results


def test_reporting_remains_available_but_cannot_be_used_to_write_lr(tmp_path):
    runtime, backend = make_runtime(tmp_path)
    fail_recovery(runtime, backend)

    class Report(BaseAgent):
        def apply(self, graph, mutations, decision):
            mutations.set_diagnostic("report_seen", True)

    assert runtime.active_agent_orchestrator().apply_agent_decision(
        Report(), AgentDecision("record_report", "inspect failure"), runtime.agent_services(),
    )
    assert runtime.state.diagnostics["report_seen"]
    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        SetLR(), AgentDecision("record_report", "hidden LR write"), runtime.agent_services(),
    )
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.25
    assert runtime.finish_result().state.status == "failed"


@pytest.mark.parametrize("mode", ["managed", "bridge"])
def test_control_recovery_flag_blocks_training_until_healthy_control_restore(mode):
    graph = Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1}))
    runtime = (Runtime(step_fn=lambda ctx: {}, graph=graph, goal=Goal(max_steps=1)) if mode == "managed"
               else GenericTrainingBridge("control-only", graph=graph, goal=Goal(max_steps=1)))
    healthy = runtime.snapshot()
    runtime.state.diagnostics["mutation_recovery_required"] = True
    with pytest.raises(RuntimeError, match="Backend recovery"):
        if mode == "managed":
            runtime.run()
        else:
            runtime.observe_step(step=1)
    with pytest.raises(RuntimeError, match="Backend recovery"):
        runtime.save_checkpoint()
    assert runtime.restore_from_payload(healthy)
    assert not runtime.state.diagnostics.get("mutation_recovery_required")
    runtime.mutations.set_learning_rate(0.02)
    assert runtime.state.learning_rate == 0.02


def test_clearing_public_diagnostics_cannot_hide_failed_compensation(tmp_path, monkeypatch):
    runtime, backend = make_runtime(tmp_path)

    def fail_compensation(_snapshot):
        raise RuntimeError("control rollback unavailable")

    monkeypatch.setattr(runtime.mutations, "restore_control", fail_compensation)

    class MutateThenFail(BaseAgent):
        name = "mutate-then-fail"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(0.02)
            raise RuntimeError("native effect outcome is uncertain")

    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        MutateThenFail(), AgentDecision("adjust_learning_rate", "fault injection", {"learning_rate": 0.02}),
        runtime.agent_services(),
    )
    runtime.state.status = "running"
    runtime.state.diagnostics.clear()
    assert runtime.mutations.recovery_required
    with pytest.raises(RuntimeError, match="Backend recovery"):
        runtime.mutations.set_learning_rate(0.03)
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.02
    assert runtime.state.status == "failed"
    assert "control rollback unavailable" in runtime.state.diagnostics["mutation_restore_error"]


@pytest.mark.server
def test_remote_fresh_intervention_cannot_bypass_native_failure(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from wetrain.server import app
    from wetrain.server.app import _experiments

    runtime, backend = make_runtime(tmp_path, bridge=True)
    fail_recovery(runtime, backend)
    name = "native-failure-gate"
    _experiments[name] = runtime
    try:
        with TestClient(app) as client:
            response = client.post(f"/experiments/{name}/intervene", json={
                "action": "set_learning_rate", "payload": {"learning_rate": 0.02},
            })
        assert response.status_code == 200 and not response.json()["allowed"]
        assert "restore native weights" in response.json()["reason"]
        assert backend.components.optimizer.param_groups[0]["lr"] == 0.25
        assert runtime.state.status == "failed"
    finally:
        _experiments.pop(name, None)


def test_control_only_payload_cannot_clear_backend_recovery_requirement(tmp_path):
    runtime, backend = make_runtime(tmp_path)
    healthy_control = runtime.snapshot()
    runtime.state.diagnostics["mutation_recovery_required"] = True
    with pytest.raises(ValueError, match="native weights must be restored"):
        runtime.restore_from_payload(healthy_control)
    assert runtime.state.diagnostics["mutation_recovery_required"]
    assert backend.loads == 0
    assert runtime.restore_latest_checkpoint()
    assert not runtime.state.diagnostics.get("mutation_recovery_required")
    assert backend.loads == 1
