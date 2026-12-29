from __future__ import annotations

import pytest

pytest.importorskip("torch")

import copy
import io

import pytest
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AgentDecision,
    BaseAgent,
    GradientClipAgent,
    InterventionPolicy,
    InterventionRule,
    MutationHandler,
    NumericLimit,
    TorchExperiment,
    TrainingState,
    UnsupportedActionError,
)
from wetrain.ops.spec_runner import build_components_from_spec
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter


def make_adapter(*, max_grad_norm: float | None = None, seed: int = 2) -> TorchRuntimeAdapter:
    torch.manual_seed(seed)
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.ones(2, 1)
    targets = torch.full((2, 1), 10.0)
    generator = torch.Generator().manual_seed(11)
    return TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=1, generator=generator),
            loss_fn=nn.MSELoss(),
            max_grad_norm=max_grad_norm,
        )
    )


def test_managed_gradient_clip_agent_changes_real_optimizer_update(tmp_path) -> None:
    inputs = torch.ones(2, 1)
    targets = torch.full((2, 1), 10.0)
    torch.manual_seed(23)
    managed_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        managed_model.weight.zero_()
    native_model = copy.deepcopy(managed_model)

    native_optimizer = torch.optim.SGD(native_model.parameters(), lr=0.1)
    for index, (batch_inputs, batch_targets) in enumerate(
        DataLoader(TensorDataset(inputs, targets), batch_size=1, shuffle=False)
    ):
        native_optimizer.zero_grad(set_to_none=True)
        loss = nn.MSELoss()(native_model(batch_inputs), batch_targets)
        loss.backward()
        if index == 1:
            clip_grad_norm_(native_model.parameters(), max_norm=0.05)
        native_optimizer.step()

    exp = (
        TorchExperiment("managed-gradient-clip")
        .artifacts(tmp_path)
        .torch(
            model=managed_model,
            optimizer=torch.optim.SGD(managed_model.parameters(), lr=0.1),
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=1, shuffle=False),
            loss_fn=nn.MSELoss(),
        )
        .goal(max_steps=2)
        .interventions(
            InterventionPolicy(
                {
                    "adjust_max_grad_norm": InterventionRule(
                        max_calls=1,
                        numeric_limits={"max_grad_norm": NumericLimit(min_value=0.0, max_value=1.0)},
                    )
                }
            )
        )
        .agent(GradientClipAgent(max_norm=0.05, trigger_norm=0.1))
    )

    result = exp.run()

    torch.testing.assert_close(managed_model.weight, native_model.weight, rtol=0, atol=0)
    assert exp.torch_adapter.components.max_grad_norm == 0.05
    assert result.state.diagnostics["intervention_counts"]["adjust_max_grad_norm"] == 1
    assert result.state.history["metrics.gradient_norm"][1][1] == pytest.approx(16.0)
    assert result.state.history["metrics.gradient_norm_after_clip"][1][1] == pytest.approx(0.05)


def test_managed_torch_capabilities_reject_state_only_actions(tmp_path) -> None:
    model = nn.Linear(1, 1)
    exp = TorchExperiment("managed-capability-gate").artifacts(tmp_path).torch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
        loss_fn=nn.MSELoss(),
    )
    profile = exp.torch_adapter.control_capabilities()
    assert profile.loop_owner == "wetrain"
    assert profile.checkpoint_owner == "wetrain"
    assert profile.for_action("adjust_max_grad_norm").supported
    assert not profile.for_action("adjust_entropy_coefficient").supported
    assert not profile.for_action("adjust_kl_coefficient").supported
    assert not profile.for_action("adjust_data_weights").supported

    handler = MutationHandler(exp.graph, TrainingState(), exp.torch_adapter)
    with pytest.raises(UnsupportedActionError, match="No managed entropy-loss binding"):
        handler.set_entropy_coefficient(0.2)
    assert "entropy_coefficient" not in handler.state.optimization


def test_managed_torch_gradient_clipping_is_disabled_for_an_existing_multi_rank_group(monkeypatch) -> None:
    adapter = make_adapter()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    capability = adapter.control_capabilities().for_action("adjust_max_grad_norm")
    assert not capability.supported
    with pytest.raises(ValueError, match="single-process, non-sharded"):
        adapter.set_max_grad_norm(0.1)


def test_failed_compound_action_rolls_back_native_gradient_clip_setting(tmp_path) -> None:
    class PartialClipAgent(BaseAgent):
        name = "partial-clip-agent"

        def decide(self, graph, state):
            return AgentDecision("adjust_max_grad_norm", "exercise rollback", {"max_grad_norm": 0.05})

        def apply(self, graph, mutations, decision):
            mutations.set_max_grad_norm(0.05)
            mutations.set_entropy_coefficient(0.2)

    model = nn.Linear(1, 1)
    exp = (
        TorchExperiment("managed-gradient-clip-rollback")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
            loss_fn=nn.MSELoss(),
        )
        .goal(max_steps=1)
        .agent(PartialClipAgent())
    )

    result = exp.run()

    assert exp.torch_adapter.components.max_grad_norm is None
    assert "max_grad_norm" not in result.graph.get("optimizer").config
    assert not result.state.diagnostics.get("mutation_recovery_required")
    assert not result.state.diagnostics.get("intervention_counts", {}).get("adjust_max_grad_norm")


def test_gradient_clip_setting_roundtrips_through_checkpoint() -> None:
    source = make_adapter(max_grad_norm=0.05, seed=31)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    payload = torch.load(io.BytesIO(checkpoint), weights_only=True)
    assert payload["max_grad_norm"] == 0.05

    expected = source.step(None)
    restored = make_adapter(seed=97)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert restored.components.max_grad_norm == 0.05
    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    for name, tensor in source.components.model.state_dict().items():
        torch.testing.assert_close(restored.components.model.state_dict()[name], tensor, rtol=0, atol=0)


def test_legacy_checkpoint_keeps_the_current_gradient_clip_configuration() -> None:
    source = make_adapter(seed=43)
    payload = torch.load(io.BytesIO(source.save_weights_bytes()), weights_only=True)
    payload.pop("max_grad_norm")
    checkpoint = io.BytesIO()
    torch.save(payload, checkpoint)

    restored = make_adapter(max_grad_norm=0.25, seed=47)
    restored.load_weights_bytes(checkpoint.getvalue())

    assert restored.components.max_grad_norm == 0.25


def test_managed_gradient_clipping_preserves_sparse_embedding_updates() -> None:
    torch.manual_seed(41)
    managed_model = nn.Embedding(6, 2, sparse=True)
    native_model = copy.deepcopy(managed_model)
    tokens = torch.tensor([[1, 1], [4, 4]], dtype=torch.long)
    targets = torch.zeros(2, 2, 2)

    native_optimizer = torch.optim.SGD(native_model.parameters(), lr=0.1)
    native_optimizer.zero_grad(set_to_none=True)
    native_loss = nn.MSELoss()(native_model(tokens), targets)
    native_loss.backward()
    native_grad = native_model.weight.grad
    assert native_grad is not None and native_grad.layout == torch.sparse_coo
    native_norm = float(torch.linalg.vector_norm(native_grad.coalesce().values()))
    coefficient = min(1.0, 0.1 / (native_norm + 1e-6))
    native_grad._values().mul_(coefficient)
    native_optimizer.step()

    managed_optimizer = torch.optim.SGD(managed_model.parameters(), lr=0.1)
    adapter = TorchRuntimeAdapter(
        TorchComponents(
            model=managed_model,
            optimizer=managed_optimizer,
            dataloader=DataLoader(TensorDataset(tokens, targets), batch_size=2),
            loss_fn=nn.MSELoss(),
            max_grad_norm=0.1,
        )
    )
    output = adapter.step(None)

    torch.testing.assert_close(managed_model.weight, native_model.weight, rtol=0, atol=0)
    assert output["metrics"]["gradient_norm"] == pytest.approx(native_norm)
    assert output["metrics"]["gradient_norm_after_clip"] <= 0.1 + 1e-6


def test_gradient_clip_setting_is_preserved_by_execution_spec() -> None:
    model = nn.Linear(1, 1)
    exp = TorchExperiment("gradient-clip-spec").torch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
        loss_fn=nn.MSELoss(),
        max_grad_norm=0.25,
    )

    spec = exp.export_execution_spec()
    components = build_components_from_spec(spec)
    assert spec.runtime["max_grad_norm"] == 0.25
    assert components.max_grad_norm == 0.25


def test_invalid_initial_gradient_clip_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_grad_norm must be a finite non-negative"):
        make_adapter(max_grad_norm=float("nan"))
