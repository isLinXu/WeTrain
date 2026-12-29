"""Native CPU contracts for managed training and shared-storage resume."""

from __future__ import annotations

import json
import random
from copy import deepcopy

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.torch]
torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import AgentDecision, BaseAgent, InterventionPolicy, TorchExperiment
from wetrain.memory.storage import StorageConfig


class WorkerRNGDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        import numpy as np

        inputs = torch.tensor(
            [float(index), random.random(), float(np.random.random()), float(torch.rand(()))],
            dtype=torch.float32,
        )
        return inputs, inputs.sum().reshape(1)


def build(name, tmp_path, *, seed=1, storage=None, steps=2, scheduler=False):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(1, 2), nn.Linear(2, 1))
    optimizer = torch.optim.SGD(
        [
            {"params": model[0].parameters(), "lr": 0.01},
            {"params": model[1].parameters(), "lr": 0.1},
        ],
        momentum=0.9,
    )
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5) if scheduler else None
    data = DataLoader(TensorDataset(torch.ones(4, 1), torch.zeros(4, 1)), batch_size=4)
    exp = (
        TorchExperiment(name)
        .artifacts(tmp_path / "artifacts")
        .torch(model=model, optimizer=optimizer, dataloader=data, loss_fn=nn.MSELoss(), scheduler=schedule)
        .goal(max_steps=steps)
    )
    if storage is not None:
        exp.storage(storage)
    return exp


def test_managed_backend_capability_contract_is_complete(tmp_path):
    profile = build("managed-capabilities", tmp_path).torch_adapter.control_capabilities()
    profile.require_complete_contract()
    assert profile.loop_owner == "wetrain"
    assert profile.checkpoint_owner == "wetrain"
    assert "optimization.*" in profile.observed_fields
    assert profile.for_action("adjust_learning_rate").write_point == "before_next_managed_step"
    assert "managed loop" in profile.stop_contract


@pytest.mark.parametrize("scheduler", [False, True])
def test_managed_differential_lr_matches_native_training(tmp_path, scheduler):
    exp = build("managed", tmp_path, scheduler=scheduler)
    native = build("native", tmp_path, scheduler=scheduler).torch_adapter.components
    for _ in range(2):
        native.optimizer.zero_grad()
        x, y = next(iter(native.dataloader))
        native.loss_fn(native.model(x), y).backward()
        native.optimizer.step()
        if native.scheduler is not None:
            native.scheduler.step()
    result = exp.run()
    managed = exp.torch_adapter.components
    assert result.state.status == "max_steps_reached"
    assert [g["lr"] for g in managed.optimizer.param_groups] == [g["lr"] for g in native.optimizer.param_groups]
    for left, right in zip(managed.model.parameters(), native.model.parameters(), strict=True):
        torch.testing.assert_close(left, right)


def test_agent_change_preserves_group_ratio_on_following_step(tmp_path):
    class Once(BaseAgent):
        name = "once"

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.005}) if state.step == 1 else None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    exp = build("agent-groups", tmp_path)
    components = exp.torch_adapter.components
    starts = []
    components.model.register_forward_pre_hook(
        lambda module, args: starts.append([g["lr"] for g in components.optimizer.param_groups])
    )
    result = exp.agent(Once()).interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0)).run()
    assert result.state.status == "max_steps_reached"
    assert starts == [[0.01, 0.1], [0.005, 0.05]]
    assert [g["lr"] for g in components.optimizer.param_groups] == [0.005, 0.05]


def test_reduce_on_plateau_uses_training_loss_and_updates_next_step(tmp_path):
    def build_run():
        torch.manual_seed(78)
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=0,
            threshold=10.0,
            threshold_mode="abs",
        )
        loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.ones(1, 1)), batch_size=1)
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )
        return model, optimizer, scheduler, loader

    consumed_lrs = []
    native_model, native_optimizer, native_scheduler, native_loader = build_run()
    for inputs, targets in [next(iter(native_loader)) for _ in range(3)]:
        native_optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(native_model(inputs), targets)
        loss.backward()
        native_optimizer.step()
        native_scheduler.step(float(loss.detach().item()))
    native_lrs = list(consumed_lrs)

    consumed_lrs.clear()
    model, optimizer, scheduler, loader = build_run()
    experiment = (
        TorchExperiment("managed-reduce-on-plateau")
        .artifacts(tmp_path / "managed")
        .torch(model=model, optimizer=optimizer, dataloader=loader, loss_fn=nn.MSELoss(), scheduler=scheduler)
        .goal(primary_metric="loss", direction="min", max_steps=3)
    )
    result = experiment.run()

    assert result.state.status == "max_steps_reached"
    assert result.state.step == scheduler.last_epoch == 3
    assert native_lrs == pytest.approx([0.1, 0.1, 0.05])
    assert consumed_lrs == pytest.approx(native_lrs)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.025)
    assert scheduler.best == pytest.approx(native_scheduler.best)
    torch.testing.assert_close(model.weight, native_model.weight)

    from wetrain.ops.spec_runner import build_components_from_spec
    from wetrain.ops.specs import TorchExecutionSpec

    spec_path = experiment.export_execution_spec().to_json(tmp_path / "plateau-spec.json")
    rebuilt = build_components_from_spec(TorchExecutionSpec.from_json(spec_path))
    assert isinstance(rebuilt.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert rebuilt.scheduler.factor == pytest.approx(0.5)
    assert rebuilt.scheduler.patience == 0
    assert rebuilt.scheduler.best == pytest.approx(scheduler.best)


def test_managed_agent_updates_tensor_learning_rate_in_place(tmp_path):
    class Once(BaseAgent):
        name = "managed-tensor-lr-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision("adjust_learning_rate", "update tensor LR", {"learning_rate": 0.05})
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    features = torch.tensor([[1.0], [2.0], [-1.0], [0.5]])
    targets = torch.tensor([[0.25], [0.5], [-0.25], [0.125]])

    def run(mode: str):
        torch.manual_seed(121)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=torch.tensor(0.1))
        lr_tensor = optimizer.param_groups[0]["lr"]
        data = DataLoader(TensorDataset(features, targets), batch_size=2, shuffle=False)
        consumed: list[tuple[bool, float]] = []

        def observe_lr(_module, _inputs):
            current = optimizer.param_groups[0]["lr"]
            consumed.append((current is lr_tensor, float(lr_tensor.item())))

        model.register_forward_pre_hook(observe_lr)
        if mode == "native":
            for step, (inputs, labels) in enumerate(data, start=1):
                if step == 2:
                    lr_tensor.fill_(0.05)
                optimizer.zero_grad(set_to_none=True)
                nn.functional.mse_loss(model(inputs), labels).backward()
                optimizer.step()
            return model, consumed, lr_tensor, None

        experiment = (
            TorchExperiment("managed-tensor-lr-agent")
            .artifacts(tmp_path / mode)
            .torch(model=model, optimizer=optimizer, dataloader=data, loss_fn=nn.MSELoss())
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .agent(Once())
        )
        result = experiment.run()
        return model, consumed, lr_tensor, result

    native_model, native_consumed, native_lr, _ = run("native")
    managed_model, managed_consumed, managed_lr, result = run("agent")

    assert [identity for identity, _value in native_consumed] == [True, True]
    assert [identity for identity, _value in managed_consumed] == [True, True]
    assert [value for _identity, value in native_consumed] == pytest.approx([0.1, 0.05])
    assert [value for _identity, value in managed_consumed] == pytest.approx([0.1, 0.05])
    assert native_lr.item() == pytest.approx(0.05)
    assert managed_lr.item() == pytest.approx(0.05)
    torch.testing.assert_close(managed_model.weight, native_model.weight, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(managed_model.bias, native_model.bias, rtol=1e-6, atol=1e-7)
    assert result is not None
    assert result.state.diagnostics["intervention_counts"]["adjust_learning_rate"] == 1


def test_shared_storage_isolates_experiments_and_resumes_each(tmp_path):
    storage = StorageConfig(backend_type="local", root=str(tmp_path / "shared"))
    a = build("experiment-A", tmp_path, seed=1, storage=storage, steps=1)
    a.run()
    a_state = deepcopy(a.torch_adapter.components.model.state_dict())
    a_bytes = (tmp_path / "shared/experiment-A/checkpoints/step-00001.json").read_bytes()
    b = build("experiment-B", tmp_path, seed=999, storage=storage, steps=1)
    starts = []
    b.torch_adapter.components.model.register_forward_pre_hook(lambda *_: starts.append(1))
    assert b.resume().run().state.step == 1
    assert starts == [1]  # B must actually train, not inherit A's completed step.
    b_state = deepcopy(b.torch_adapter.components.model.state_dict())
    assert any(not torch.equal(value, b_state[key]) for key, value in a_state.items())
    assert (tmp_path / "shared/experiment-A/checkpoints/step-00001.json").read_bytes() == a_bytes
    for name, expected in [("experiment-A", a_state), ("experiment-B", b_state)]:
        resumed = build(name, tmp_path, seed=123, storage=storage, steps=1)
        calls = []
        resumed.torch_adapter.components.model.register_forward_pre_hook(lambda *_: calls.append(1))
        resumed.resume().run()
        assert calls == []
        assert all(
            torch.equal(value, resumed.torch_adapter.components.model.state_dict()[key])
            for key, value in expected.items()
        )


def test_torch_resume_rejects_foreign_identity_before_native_load(tmp_path):
    exp = build("victim", tmp_path, steps=1)
    exp.run()
    path = tmp_path / "artifacts/victim/checkpoints/step-00001.json"
    payload = json.loads(path.read_text())
    payload["experiment"] = "other-experiment"
    path.write_text(json.dumps(payload))
    fresh = build("victim", tmp_path, seed=333, steps=2)
    before = deepcopy(fresh.torch_adapter.components.model.state_dict())
    with pytest.raises(ValueError, match="experiment does not match"):
        fresh.resume().run()
    assert all(
        torch.equal(value, fresh.torch_adapter.components.model.state_dict()[key]) for key, value in before.items()
    )


def test_worker_rng_replay_publishes_checkpoints_only_at_epoch_boundaries(tmp_path):
    class DatasetIdentity:
        def state_dict(self):
            return {"dataset": "worker-boundary-test-v1", "length": 12}

        def validate_state_dict(self, state):
            if state != {"dataset": "worker-boundary-test-v1", "length": 12}:
                raise ValueError("worker dataset identity does not match")

        def load_state_dict(self, state):
            self.validate_state_dict(state)

    def build_worker_experiment(seed):
        torch.manual_seed(seed)
        dataloader = DataLoader(
            WorkerRNGDataset(),
            batch_size=3,
            shuffle=True,
            num_workers=1,
            persistent_workers=False,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(41),
        )
        model = nn.Linear(4, 1)
        return (
            TorchExperiment("worker-boundary-checkpoints")
            .artifacts(tmp_path / "artifacts")
            .torch(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.9),
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                data_state_provider=DatasetIdentity(),
                capture_rng_state=True,
                replay_worker_rng_state=True,
            )
            .goal(max_steps=5)
        )

    experiment = build_worker_experiment(seed=1)

    result = experiment.run()

    assert result.state.status == "max_steps_reached"
    checkpoint_dir = tmp_path / "artifacts/worker-boundary-checkpoints/checkpoints"
    checkpoint_paths = sorted(checkpoint_dir.glob("step-*.json"))
    assert [path.name for path in checkpoint_paths] == ["step-00004.json"]
    manifest = json.loads(checkpoint_paths[0].read_text(encoding="utf-8"))
    weights_reference = manifest["torch_weights_ref"]
    weights_path = checkpoint_dir / f"step-00004.weights-{weights_reference['generation']}.pt"
    assert weights_path.is_file()
    assert not (checkpoint_dir / "step-00005.json").exists()

    expected_parameters = {
        name: value.detach().clone()
        for name, value in experiment.torch_adapter.components.model.state_dict().items()
    }
    expected_optimizer = deepcopy(experiment.torch_adapter.components.optimizer.state_dict())
    resumed = build_worker_experiment(seed=999)
    resumed_result = resumed.resume().run()

    assert resumed_result.state.step == 5
    for name, value in resumed.torch_adapter.components.model.state_dict().items():
        torch.testing.assert_close(value, expected_parameters[name], rtol=0, atol=0)
    actual_optimizer = resumed.torch_adapter.components.optimizer.state_dict()
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]
    for parameter_id, state in expected_optimizer["state"].items():
        for key, value in state.items():
            restored_value = actual_optimizer["state"][parameter_id][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(restored_value, value, rtol=0, atol=0)
            else:
                assert restored_value == value
