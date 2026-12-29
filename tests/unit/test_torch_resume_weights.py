"""TorchExperiment resume + weight sidecar regressions."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import io
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import AdaptiveLRAgent, AgentPolicyAdapter, MutationOutcome
from wetrain.core.execution import ExecutionConfig
from wetrain.memory.checkpoint import CheckpointManager
from wetrain.memory.storage import InMemoryStorageBackend, StorageConfig
from wetrain.torch.torch_backend import TorchExperiment
from wetrain.torch.torch_distributed import TorchDistributedMixin

pytestmark = pytest.mark.torch


def _build_exp(
    name: str,
    root: Path,
    *,
    max_steps: int,
    seed: int = 0,
    storage: StorageConfig | None = None,
) -> TorchExperiment:
    torch.manual_seed(seed)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = 2.0 * x + 0.5
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
    exp = (
        TorchExperiment(name)
        .artifacts(root)
        .torch(model=model, optimizer=optimizer, dataloader=loader, loss_fn=nn.MSELoss())
        .goal(primary_metric="loss", direction="min", target=1e-12, max_steps=max_steps)
    )
    if storage is not None:
        exp = exp.storage(storage)
    return exp


def test_torch_resume_continues_steps_and_restores_weights(tmp_path: Path) -> None:
    first = _build_exp("torch-resume", tmp_path, max_steps=8, seed=1)
    first_result = first.run()
    assert first_result.state.step == 8
    weight_after_first = first.torch_adapter._mutable_model().weight.detach().clone()
    manager = CheckpointManager(tmp_path / "torch-resume" / "checkpoints")
    sidecar = manager.weights_path_for_reference(8, manager.load_step(8)["torch_weights_ref"])
    assert sidecar.exists()
    payload = (tmp_path / "torch-resume" / "checkpoints" / "step-00008.json").read_text(encoding="utf-8")
    assert '"torch_weights": "sidecar"' in payload

    second = _build_exp("torch-resume", tmp_path, max_steps=12, seed=99)
    # Fresh model starts from a different initialization; resume must overwrite it.
    assert not torch.allclose(second.torch_adapter._mutable_model().weight.detach(), weight_after_first)
    second_result = second.resume(enabled=True).run()
    assert second_result.state.step == 12
    # After restore + 4 more steps the weight should still be near the checkpointed
    # trajectory, not a full restart from the seed=99 init.
    restored_then_trained = second.torch_adapter._mutable_model().weight.detach()
    assert torch.allclose(restored_then_trained, weight_after_first, atol=0.35)


def test_torch_resume_raises_when_weights_sidecar_missing(tmp_path: Path) -> None:
    _build_exp("torch-missing", tmp_path, max_steps=3, seed=2).run()
    manager = CheckpointManager(tmp_path / "torch-missing" / "checkpoints")
    sidecar = manager.weights_path_for_reference(3, manager.load_step(3)["torch_weights_ref"])
    assert sidecar.exists()
    sidecar.unlink()
    with pytest.raises(ValueError, match="weights sidecar missing"):
        _build_exp("torch-missing", tmp_path, max_steps=6, seed=3).resume(enabled=True).run()


def test_torch_resume_rejects_incompatible_optimizer_state(tmp_path: Path) -> None:
    _build_exp("bad-optimizer", tmp_path, max_steps=2).run()
    manager = CheckpointManager(tmp_path / "bad-optimizer" / "checkpoints")
    payload = torch.load(io.BytesIO(manager.load_weights_bytes(2)), weights_only=True)
    payload["optimizer"]["param_groups"] = []
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    manager.save_with_weights(2, manager.load_step(2), buffer.getvalue())
    with pytest.raises(ValueError, match="parameter groups"):
        _build_exp("bad-optimizer", tmp_path, max_steps=4).resume(enabled=True).run()


def test_torch_resume_via_local_storage_backend(tmp_path: Path) -> None:
    storage_root = tmp_path / "remote-store"
    storage = StorageConfig(backend_type="local", root=str(storage_root))
    first = _build_exp("torch-storage", tmp_path, max_steps=5, seed=4, storage=storage)
    first.run()
    weight_after_first = first.torch_adapter._mutable_model().weight.detach().clone()
    manager = CheckpointManager(storage_root / "torch-storage" / "checkpoints")
    weights_key = manager.weights_path_for_reference(5, manager.load_step(5)["torch_weights_ref"])
    assert weights_key.exists()
    # JSON checkpoint lives in storage, not the experiment artifacts directory.
    assert not (tmp_path / "torch-storage" / "checkpoints" / "step-00005.json").exists()

    second = _build_exp("torch-storage", tmp_path, max_steps=8, seed=77, storage=storage)
    assert not torch.allclose(second.torch_adapter._mutable_model().weight.detach(), weight_after_first)
    result = second.resume(enabled=True).run()
    assert result.state.step == 8
    assert torch.allclose(
        second.torch_adapter._mutable_model().weight.detach(),
        weight_after_first,
        atol=0.35,
    )


def test_torch_resume_restores_agent_policy_adapter_state(tmp_path: Path) -> None:
    source_agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    source_adapter = AgentPolicyAdapter(source_agent, learning_rate=0.1, history_window=3)
    source_outcome = MutationOutcome(
        action="adjust_learning_rate",
        agent_name=source_agent.name,
        applied_step=1,
        evaluated_step=2,
        metric_before=1.0,
        metric_after=1.5,
        trend_before=-0.1,
        trend_after=0.1,
        causal_effect=-0.2,
        confidence=1.0,
        category="harmful",
    )
    source_adapter.record_outcome(source_outcome)
    first = _build_exp("torch-agent-resume", tmp_path, max_steps=2, seed=13).agent(source_agent)
    first.run()

    restored_agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    restored_adapter = AgentPolicyAdapter(restored_agent, learning_rate=0.1, history_window=3)
    second = _build_exp("torch-agent-resume", tmp_path, max_steps=4, seed=99).agent(restored_agent)
    result = second.resume(enabled=True).run()

    assert result.state.step == 4
    assert [item.outcome_id for item in restored_adapter.outcomes] == [source_outcome.outcome_id]
    assert restored_adapter.updates == source_adapter.updates
    assert restored_agent.patience == source_agent.patience
    assert restored_agent.reduce_factor == source_agent.reduce_factor


def test_checkpoint_manager_weight_sidecar_roundtrip_and_prune(tmp_path: Path) -> None:
    storage = InMemoryStorageBackend()
    mgr = CheckpointManager(directory=tmp_path / "ckpts", storage=storage)
    mgr.save_weights_bytes(1, b"w1")
    mgr.save(1, {"step": 1, "torch_weights": "sidecar"})
    mgr.save_weights_bytes(2, b"w2")
    mgr.save(2, {"step": 2, "torch_weights": "sidecar"})
    mgr.save_weights_bytes(3, b"w3")
    mgr.save(3, {"step": 3, "torch_weights": "sidecar"})

    assert mgr.load_weights_bytes(2) == b"w2"
    assert mgr.list_steps() == [1, 2, 3]
    deleted = mgr.prune_keep_last(1)
    assert deleted == [1, 2]
    assert mgr.list_steps() == [3]
    assert mgr.load_weights_bytes(1) is None
    assert mgr.load_weights_bytes(2) is None
    assert mgr.load_weights_bytes(3) == b"w3"


def test_distributed_world_size_without_init_method_hard_fails_when_strict() -> None:
    class _Stub(TorchDistributedMixin):
        def __init__(self) -> None:
            self.execution = ExecutionConfig(mode="ddp", world_size=2, init_method=None, strict_distributed=True)
            self.device = torch.device("cpu")
            self._distributed_supported = False
            self.components = type("C", (), {"model": nn.Linear(1, 1)})()

        def _wrap_fsdp(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

        def _wrap_deepspeed_zero(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

    stub = _Stub()
    with pytest.raises(RuntimeError, match="init_method"):
        stub._maybe_enable_distributed()


def test_distributed_world_size_without_init_method_soft_fallback() -> None:
    class _Stub(TorchDistributedMixin):
        def __init__(self) -> None:
            self.execution = ExecutionConfig(mode="ddp", world_size=2, init_method=None)
            self.device = torch.device("cpu")
            self._distributed_supported = False
            self.components = type("C", (), {"model": nn.Linear(1, 1)})()

        def _wrap_fsdp(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

        def _wrap_deepspeed_zero(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

    stub = _Stub()
    stub._maybe_enable_distributed()
    assert stub._distributed_supported is False
    assert "init_method" in stub._distributed_fallback_reason


def test_env_init_without_master_env_soft_fallback() -> None:
    class _Stub(TorchDistributedMixin):
        def __init__(self) -> None:
            self.execution = ExecutionConfig(mode="ddp", world_size=2, init_method="env://")
            self.device = torch.device("cpu")
            self._distributed_supported = False
            self.components = type("C", (), {"model": nn.Linear(1, 1)})()

        def _wrap_fsdp(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

        def _wrap_deepspeed_zero(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

    stub = _Stub()
    stub._maybe_enable_distributed()
    assert stub._distributed_supported is False
    assert "MASTER_ADDR" in stub._distributed_fallback_reason


def test_env_init_without_master_env_strict_fails() -> None:
    class _Stub(TorchDistributedMixin):
        def __init__(self) -> None:
            self.execution = ExecutionConfig(
                mode="ddp",
                world_size=2,
                init_method="env://",
                strict_distributed=True,
            )
            self.device = torch.device("cpu")
            self._distributed_supported = False
            self.components = type("C", (), {"model": nn.Linear(1, 1)})()

        def _wrap_fsdp(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

        def _wrap_deepspeed_zero(self) -> None:  # pragma: no cover
            raise AssertionError("should not wrap")

    stub = _Stub()
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        stub._maybe_enable_distributed()
