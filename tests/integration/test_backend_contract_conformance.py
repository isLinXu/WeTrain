"""The public backend test helper accepts a real external PyTorch training loop."""
from __future__ import annotations

from collections.abc import Mapping
from math import isclose

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from wetrain import AgentDecision, BaseAgent, EarlyStoppingAgent, Experiment, InterventionPolicy
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def _batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(816)
    return [
        (torch.randn(4, 3, generator=generator), torch.randn(4, 1, generator=generator))
        for _ in range(2)
    ]


def _native_run(*, controlled: bool) -> BackendTrainingEvidence:
    torch.manual_seed(815)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    losses: list[float] = []
    used_lrs: list[float] = []
    for step, (inputs, targets) in enumerate(_batches(), start=1):
        if controlled and step == 2:
            optimizer.param_groups[0]["lr"] = 0.02
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return BackendTrainingEvidence(
        model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
        optimizer_state=optimizer.state_dict(),
        trajectory=losses,
        updates=len(losses),
        controls={"adjust_learning_rate": used_lrs},
    )


def _foreign_run(tmp_path, *, controlled: bool) -> BackendTrainingEvidence:
    torch.manual_seed(815)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    class OneStepLR(BaseAgent):
        name = "conformance-lr-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "conformance test native update boundary",
                    {"learning_rate": 0.02},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    experiment = (
        Experiment(f"contract-helper-{'agent' if controlled else 'observe'}")
        .artifacts(tmp_path / ("agent" if controlled else "observe"))
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=1,
                cooldown_steps=0,
                min_lr=1e-4,
                max_lr=0.1,
            )
        )
    )
    if controlled:
        experiment.agent(OneStepLR())
    adapter = experiment.foreign_adapter(optimizer=optimizer)
    losses: list[float] = []
    used_lrs: list[float] = []
    for step, (inputs, targets) in enumerate(_batches(), start=1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        adapter.report_step(
            {"loss": losses[-1]},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            run_agents=controlled,
            save_checkpoint=False,
        )
    adapter.finish()
    return BackendTrainingEvidence(
        model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
        optimizer_state=optimizer.state_dict(),
        trajectory=losses,
        updates=len(losses),
        controls={"adjust_learning_rate": used_lrs},
    )


def _stop_batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(827)
    return [
        (torch.randn(4, 3, generator=generator), torch.randn(4, 1, generator=generator))
        for _ in range(6)
    ]


def _native_stop_run() -> BackendStopEvidence:
    torch.manual_seed(828)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    losses: list[float] = []
    used_lrs: list[float] = []
    stop_signal_steps: list[int] = []
    best_val_loss: float | None = None
    best_step = 0
    for step, (inputs, targets) in enumerate(_stop_batches(), start=1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        # Model a framework-native patience=2 policy over the same fixed validation metric.
        val_loss = 0.5
        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
        if step - best_step >= 2:
            stop_signal_steps.append(step)
            break
    return BackendStopEvidence(
        BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            trajectory=losses,
            updates=len(losses),
            controls={"adjust_learning_rate": used_lrs},
        ),
        stop_signal_steps=tuple(stop_signal_steps),
    )


def _foreign_stop_run(tmp_path) -> BackendStopEvidence:
    torch.manual_seed(828)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    experiment = (
        Experiment("contract-helper-stop-agent")
        .artifacts(tmp_path / "stop-agent")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="val_loss", direction="min", target=None, max_steps=6)
        .agent(EarlyStoppingAgent(metric="val_loss", patience=2, min_steps=1))
    )
    adapter = experiment.foreign_adapter(optimizer=optimizer)
    losses: list[float] = []
    used_lrs: list[float] = []
    stop_signal_steps: list[int] = []
    for step, (inputs, targets) in enumerate(_stop_batches(), start=1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        result = adapter.report_step(
            {"loss": losses[-1], "val_loss": 0.5},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            save_checkpoint=False,
        )
        if result.should_stop:
            stop_signal_steps.append(step)
            break
    adapter.finish()
    return BackendStopEvidence(
        BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            trajectory=losses,
            updates=len(losses),
            controls={"adjust_learning_rate": used_lrs},
        ),
        stop_signal_steps=tuple(stop_signal_steps),
    )


class _CheckpointedOneShotLR(BaseAgent):
    name = "contract-helper-recovery-agent"

    def __init__(self) -> None:
        self.done = False
        self._set_checkpoint_config({"first_lr": 0.02, "retry_lr": 0.04})

    def decide(self, graph, state):
        if self.done:
            return None
        learning_rate = 0.02 if state.step == 1 else 0.04
        return AgentDecision(
            "adjust_learning_rate",
            "exercise checkpointed Agent and governance state",
            {"learning_rate": learning_rate},
        )

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])
        self.done = True

    def checkpoint_state(self):
        return {"done": self.done}

    def validate_checkpoint_state(self, state):
        if not isinstance(state, dict) or set(state) != {"done"} or type(state["done"]) is not bool:
            raise ValueError("invalid conformance recovery agent state")

    def load_checkpoint_state(self, state):
        self.validate_checkpoint_state(state)
        self.done = state["done"]


def _recovery_batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(829)
    return [
        (torch.randn(4, 3, generator=generator), torch.randn(4, 1, generator=generator))
        for _ in range(4)
    ]


def _recovery_experiment(artifact_dir, agent: BaseAgent, *, resume: bool = False) -> Experiment:
    experiment = (
        Experiment("contract-helper-recovery")
        .artifacts(artifact_dir)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=None, max_steps=4)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=3,
                cooldown_steps=0,
                min_lr=1e-4,
                max_lr=0.1,
            )
        )
        .agent(agent)
    )
    if resume:
        experiment.resume(from_step=2, prune_old=False)
    return experiment


def _recovery_model_and_optimizer():
    torch.manual_seed(830)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return model, optimizer


def _uninterrupted_recovery_run(tmp_path) -> BackendRecoveryEvidence:
    model, optimizer = _recovery_model_and_optimizer()
    agent = _CheckpointedOneShotLR()
    adapter = _recovery_experiment(tmp_path / "uninterrupted-artifacts", agent).foreign_adapter(
        optimizer=optimizer
    )
    losses: list[float] = []
    used_lrs: list[float] = []
    for step, (inputs, targets) in enumerate(_recovery_batches(), start=1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        result = adapter.report_step(
            {"loss": losses[-1]},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            save_checkpoint=False,
        )
        if result.should_stop:
            break
    adapter.finish()
    return BackendRecoveryEvidence(
        BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            trajectory=losses,
            updates=len(losses),
            controls={"adjust_learning_rate": used_lrs},
        ),
        agent_state=agent.checkpoint_state(),
        governance_state=adapter.bridge.intervention_tracker.to_dict(),
    )


def _interrupted_resumed_run(tmp_path) -> BackendRecoveryEvidence:
    checkpoint_step = 2
    artifact_dir = tmp_path / "resumed-artifacts"
    native_checkpoint_path = tmp_path / "native-checkpoint.pt"
    model, optimizer = _recovery_model_and_optimizer()
    agent = _CheckpointedOneShotLR()
    adapter = _recovery_experiment(artifact_dir, agent).foreign_adapter(optimizer=optimizer)
    losses: list[float] = []
    used_lrs: list[float] = []
    for step, (inputs, targets) in enumerate(_recovery_batches(), start=1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        adapter.report_step(
            {"loss": losses[-1]},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            save_checkpoint=step == checkpoint_step,
        )
        if step == checkpoint_step:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, native_checkpoint_path)
            break

    sidecar_at_checkpoint = adapter.bridge.checkpoint_manager.load_step(checkpoint_step)
    assert sidecar_at_checkpoint is not None
    adapter.finish(status="stopped")
    del adapter, agent, model, optimizer

    model, optimizer = _recovery_model_and_optimizer()
    native_checkpoint = torch.load(native_checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(native_checkpoint["model"])
    optimizer.load_state_dict(native_checkpoint["optimizer"])
    native_checkpoint_loaded = True

    agent = _CheckpointedOneShotLR()
    adapter = _recovery_experiment(artifact_dir, agent, resume=True).foreign_adapter(optimizer=optimizer)
    sidecar_loaded = (
        adapter.bridge.state.step == checkpoint_step
        and agent.done
        and adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    )
    for step, (inputs, targets) in enumerate(_recovery_batches()[checkpoint_step:], start=checkpoint_step + 1):
        used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        result = adapter.report_step(
            {"loss": losses[-1]},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            save_checkpoint=False,
        )
        if result.should_stop:
            break
    adapter.finish()
    return BackendRecoveryEvidence(
        BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            trajectory=losses,
            updates=len(losses),
            controls={"adjust_learning_rate": used_lrs},
        ),
        agent_state=agent.checkpoint_state(),
        governance_state=adapter.bridge.intervention_tracker.to_dict(),
        resumed_from_step=checkpoint_step,
        native_checkpoint_loaded=native_checkpoint_loaded,
        wetrain_sidecar_loaded=sidecar_loaded,
    )


def _equal(left, right) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float) and isinstance(right, float):
        return isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)
    return left == right


def test_backend_contract_helper_checks_real_native_training_updates(tmp_path):
    probe_model = nn.Linear(3, 1)
    probe_optimizer = torch.optim.SGD(probe_model.parameters(), lr=0.1, momentum=0.9)
    probe = (
        Experiment("contract-helper-capabilities")
        .artifacts(tmp_path / "probe")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=[0.1, 0.02],
        native_baseline=lambda: _native_run(controlled=False),
        observe_only=lambda: _foreign_run(tmp_path, controlled=False),
        native_reference=lambda: _native_run(controlled=True),
        agent_controlled=lambda: _foreign_run(tmp_path, controlled=True),
        values_equal=_equal,
    )


def test_backend_stop_contract_checks_real_foreign_loop_honors_agent_stop(tmp_path):
    probe = (
        Experiment("contract-helper-stop-capabilities")
        .artifacts(tmp_path / "stop-probe")
        .goal(primary_metric="val_loss", direction="min", target=None, max_steps=6)
        .foreign_adapter()
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=3,
        native_reference=_native_stop_run,
        agent_controlled=lambda: _foreign_stop_run(tmp_path),
        values_equal=_equal,
    )


def test_backend_recovery_contract_checks_real_native_checkpoint_and_sidecar(tmp_path):
    _, probe_optimizer = _recovery_model_and_optimizer()
    probe = _recovery_experiment(
        tmp_path / "recovery-probe",
        _CheckpointedOneShotLR(),
    ).foreign_adapter(optimizer=probe_optimizer)
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    assert_backend_recovery_contract(
        capabilities,
        resumed_from_step=2,
        final_step=4,
        uninterrupted=lambda: _uninterrupted_recovery_run(tmp_path),
        interrupted_resumed=lambda: _interrupted_resumed_run(tmp_path),
        values_equal=_equal,
    )
