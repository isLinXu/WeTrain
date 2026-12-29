"""Real CPU Gloo checks for rank-local Managed Torch data and RNG recovery."""

from __future__ import annotations

import io
import json
import random
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.data import DataLoader, Sampler, TensorDataset

try:
    import numpy as np
except ImportError:  # pragma: no cover - NumPy is optional for RNG checkpointing
    np = None

from wetrain.core.execution import ExecutionConfig
from wetrain.core.runtime_core import _RuntimeCore
from wetrain.memory.checkpoint import CheckpointManager
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter

pytestmark = [pytest.mark.integration, pytest.mark.torch]


class _CheckpointRuntime(_RuntimeCore):
    def __init__(self, directory: Path, backend: TorchRuntimeAdapter) -> None:
        self.checkpoint_manager = CheckpointManager(directory)
        self.backend = backend
        self.state = SimpleNamespace(step=1)

    def snapshot(self) -> dict[str, Any]:
        return {"step": self.state.step, "state": {"step": self.state.step, "epoch": 0}}


class _RankCursorSampler(Sampler[int]):
    def __init__(self, rank: int, cursor: int) -> None:
        self.rank = rank
        self.cursor = cursor

    def __iter__(self):
        return iter(range(4))

    def __len__(self) -> int:
        return 4

    def state_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "cursor": self.cursor}

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("rank") != self.rank:
            raise ValueError("sampler rank does not match")
        cursor = state.get("cursor")
        if type(cursor) is not int or not 0 <= cursor <= 10:
            raise ValueError("sampler cursor is invalid")

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.cursor = state["cursor"]


class _TrainingRankSampler(Sampler[int]):
    """A two-item, rank-local sampler whose cursor determines the next sample."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.indices = [rank, rank + 2]
        self.cursor = 0
        self.last_index: int | None = None

    def __iter__(self):
        while self.cursor < len(self.indices):
            self.last_index = self.indices[self.cursor]
            self.cursor += 1
            yield self.last_index

    def __len__(self) -> int:
        return len(self.indices)

    def state_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "indices": self.indices, "cursor": self.cursor}

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("rank") != self.rank or state.get("indices") != self.indices:
            raise ValueError("rank-local sampler identity does not match")
        cursor = state.get("cursor")
        if type(cursor) is not int or not 0 <= cursor <= len(self.indices):
            raise ValueError("rank-local sampler cursor is invalid")

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.cursor = state["cursor"]
        self.last_index = None


class _StochasticRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=0.35)
        self.linear = nn.Linear(1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scale = 0.5 + random.random()
        if np is not None:
            scale *= 0.5 + float(np.random.random())
        return self.linear(self.dropout(inputs) * scale)


def _adapter(rank: int, cursor: int) -> tuple[TorchRuntimeAdapter, _RankCursorSampler]:
    dataset = TensorDataset(torch.ones(4, 1), torch.zeros(4, 1))
    sampler = _RankCursorSampler(rank, cursor)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    adapter = TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(dataset, sampler=sampler, batch_size=1),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(
                mode="ddp",
                world_size=2,
                rank=rank,
                init_method="env://",
                ddp_backend="gloo",
                strict_distributed=True,
            ),
            data_state_provider=sampler,
        )
    )
    return adapter, sampler


def _training_adapter(rank: int) -> tuple[TorchRuntimeAdapter, _TrainingRankSampler]:
    torch.manual_seed(734 + rank)
    random.seed(181 + rank)
    if np is not None:
        np.random.seed(293 + rank)
    dataset = TensorDataset(
        torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
        torch.tensor([[3.0], [5.0], [7.0], [9.0]]),
    )
    sampler = _TrainingRankSampler(rank)
    model = _StochasticRegressor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    adapter = TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(dataset, sampler=sampler, batch_size=1),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(
                mode="ddp",
                world_size=2,
                rank=rank,
                init_method="env://",
                ddp_backend="gloo",
                strict_distributed=True,
            ),
            data_state_provider=sampler,
            capture_rng_state=True,
        )
    )
    return adapter, sampler


def _training_snapshot(adapter: TorchRuntimeAdapter) -> dict[str, Any]:
    model = adapter._mutable_model()
    optimizer = adapter.components.optimizer
    return {
        "parameters": {name: tensor.detach().cpu().reshape(-1).tolist() for name, tensor in model.state_dict().items()},
        "momentum": [
            optimizer.state[parameter]["momentum_buffer"].detach().cpu().reshape(-1).tolist()
            for parameter in model.parameters()
        ],
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
    }


def _worker(rank: int, directory: str, phase: str) -> None:
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'init-{phase}'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        if phase in {"async_readiness_error", "async_not_ready"}:
            source, _ = _training_adapter(rank)
            runtime = _CheckpointRuntime(root / "async-readiness-error-checkpoints", source)

            def allow_checkpoint_recovery() -> None:
                return None

            checkpoint_events: list[str] = []

            def record_checkpoint_event(name: str, *args: Any, **kwargs: Any) -> None:
                checkpoint_events.append(name)

            runtime._require_checkpoint_recovery = allow_checkpoint_recovery
            runtime.event_log = SimpleNamespace(emit=record_checkpoint_event)
            runtime.agents = []
            exports: list[bool] = []
            if rank == 1:
                if phase == "async_readiness_error":

                    def fail_async_readiness_check() -> bool:
                        raise RuntimeError("rank-local async checkpoint readiness failed")

                    checkpoint_safe = fail_async_readiness_check
                else:

                    def report_async_not_ready() -> bool:
                        return False

                    checkpoint_safe = report_async_not_ready
            else:

                def report_async_ready() -> bool:
                    return True

                checkpoint_safe = report_async_ready
            runtime._active_async_agent_worker = SimpleNamespace(checkpoint_safe=checkpoint_safe)

            def track_export() -> bytes:
                exports.append(True)
                return b"weights"

            source.export_checkpoint_weights = track_export
            record: dict[str, Any]
            try:
                result = _RuntimeCore.save_checkpoint(runtime)
            except RuntimeError as exc:
                assert phase == "async_readiness_error"
                error = str(exc)
                assert checkpoint_events == []
                record = {"error": error}
            else:
                assert phase == "async_not_ready"
                assert result is None
                assert checkpoint_events == ["checkpoint_skipped"]
                record = {"skipped": True}
            assert exports == []
            assert runtime.checkpoint_manager.list_steps() == []
            (root / f"rank-{rank}.json").write_text(json.dumps(record))
            return

        if phase == "checkpoint_not_ready":
            source, _ = _training_adapter(rank)
            runtime = _CheckpointRuntime(root / "not-ready-checkpoints", source)
            exports: list[bool] = []
            if rank == 1:

                def report_not_ready() -> bool:
                    return False

                source.checkpoint_ready = report_not_ready

            def track_export() -> bytes:
                exports.append(True)
                return b"weights"

            source.export_checkpoint_weights = track_export
            result = runtime._save_checkpoint_payload(source)
            assert result is None
            assert exports == []
            assert runtime.checkpoint_manager.list_steps() == []
            (root / f"rank-{rank}.json").write_text(json.dumps({"skipped": True}))
            return

        if phase == "readiness_error":
            source, _ = _training_adapter(rank)
            runtime = _CheckpointRuntime(root / "readiness-error-checkpoints", source)
            exports: list[bool] = []
            if rank == 1:

                def fail_readiness_check() -> bool:
                    raise RuntimeError("rank-local checkpoint readiness failed")

                source.checkpoint_ready = fail_readiness_check

            def track_export() -> bytes:
                exports.append(True)
                return b"weights"

            source.export_checkpoint_weights = track_export
            try:
                runtime._save_checkpoint_payload(source)
            except RuntimeError as exc:
                error = str(exc)
            else:
                raise AssertionError("rank-local readiness failure should reject every rank")
            assert exports == []
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        if phase == "runtime_publication_failure":
            source, _ = _training_adapter(rank)
            runtime = _CheckpointRuntime(root / "runtime-failure-checkpoints", source)
            original_save_with_weights = CheckpointManager.save_with_weights
            if rank == 0:

                def fail_publication(
                    manager: CheckpointManager,
                    step: int,
                    payload: dict[str, Any],
                    weights: bytes,
                ) -> None:
                    raise OSError("rank-zero checkpoint publication failed")

                CheckpointManager.save_with_weights = fail_publication
            try:
                runtime._save_checkpoint_payload(source)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            else:
                raise AssertionError("rank-zero runtime publication failure should reject every rank")
            finally:
                CheckpointManager.save_with_weights = original_save_with_weights
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        if phase == "snapshot_failure":
            source, _ = _training_adapter(rank)
            if rank == 1:

                def fail_model_snapshot() -> dict[str, Any]:
                    raise RuntimeError("rank-local model snapshot failed")

                source._model_state_dict_for_checkpoint = fail_model_snapshot
            try:
                source.save_weights_bytes()
            except ValueError as exc:
                error = str(exc)
            else:
                raise AssertionError("rank-local snapshot failure should reject every rank")
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        if phase == "serialization_failure":
            source, _ = _training_adapter(rank)
            if rank == 0:

                def fail_serialization(payload: dict[str, Any]) -> bytes:
                    raise RuntimeError("rank-zero checkpoint serialization failed")

                source._serialize_checkpoint_payload = fail_serialization
            try:
                source.save_weights_bytes()
            except ValueError as exc:
                error = str(exc)
            else:
                raise AssertionError("rank-zero serialization failure should reject every rank")
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        if phase == "persistence_failure":
            source, _ = _training_adapter(rank)
            original_write_bytes = Path.write_bytes
            if rank == 0:

                def fail_path_write(path: Path, data: bytes) -> int:
                    raise OSError("rank-zero checkpoint persistence failed")

                Path.write_bytes = fail_path_write
            try:
                source.save_weights(root / "weights.pt")
            except ValueError as exc:
                error = str(exc)
            else:
                raise AssertionError("rank-zero persistence failure should reject every rank")
            finally:
                Path.write_bytes = original_write_bytes
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        if phase == "trajectory":
            reference, reference_sampler = _training_adapter(rank)
            reference.step(None)
            reference_step_two = reference.step(None)
            reference_snapshot = _training_snapshot(reference)
            reference_next_index = reference_sampler.last_index

            source, _ = _training_adapter(rank)
            source.step(None)
            runtime = _CheckpointRuntime(root / "trajectory-checkpoints", source)
            publication = runtime._save_checkpoint_payload(source)
            assert (publication is not None) is (rank == 0)
            control_payload = runtime.checkpoint_manager.load_step(1)
            assert control_payload is not None
            checkpoint = runtime.checkpoint_manager.load_weights_bytes(1)
            assert checkpoint is not None
            native_payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
            rng_payload = native_payload["torch_rng_state"]
            assert rng_payload["schema_version"] == 3
            assert rng_payload["world_size"] == 2
            rank_rng_zero, rank_rng_one = rng_payload["rank_states"]
            assert not torch.equal(rank_rng_zero["cpu_state"], rank_rng_one["cpu_state"])
            assert rank_rng_zero["python_state"] != rank_rng_one["python_state"]
            if np is not None:
                assert rank_rng_zero["numpy_state"] != rank_rng_one["numpy_state"]

            resumed, resumed_sampler = _training_adapter(rank)
            restore_runtime = _CheckpointRuntime(root / "trajectory-checkpoints", resumed)
            restore = restore_runtime._prepare_torch_restore(control_payload, restored_step=1)
            assert restore is not None
            restore()
            resumed_step_two = resumed.step(None)
            (root / f"rank-{rank}.json").write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "reference": reference_snapshot,
                        "resumed": _training_snapshot(resumed),
                        "reference_next_index": reference_next_index,
                        "resumed_next_index": resumed_sampler.last_index,
                        "reference_loss": reference_step_two["metrics"]["loss"],
                        "resumed_loss": resumed_step_two["metrics"]["loss"],
                        "reference_cursor": reference_sampler.cursor,
                        "resumed_cursor": resumed_sampler.cursor,
                        "rng_schema_version": rng_payload["schema_version"],
                    }
                )
            )
            return

        if phase == "invalid_rng":
            source, _ = _training_adapter(rank)
            runtime = _CheckpointRuntime(root / "rng-checkpoints", source)
            runtime._save_checkpoint_payload(source)
            checkpoint = runtime.checkpoint_manager.load_weights_bytes(1)
            assert checkpoint is not None
            payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
            if rank == 1:
                payload["torch_rng_state"]["schema_version"] = 3.0
            corrupt_buffer = io.BytesIO()
            torch.save(payload, corrupt_buffer)

            target, _ = _training_adapter(rank)
            before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
            try:
                target.load_weights_bytes(corrupt_buffer.getvalue())
            except ValueError as exc:
                error = str(exc)
            else:
                raise AssertionError("invalid rank-local RNG schema should reject checkpoint restore")
            after = target.components.model.state_dict()
            assert all(torch.equal(before[name], after[name]) for name in before)
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        source_cursor = 13 if phase == "invalid" and rank == 1 else rank + 3
        source, _ = _adapter(rank, source_cursor)
        runtime = _CheckpointRuntime(root / "checkpoints", source)
        if phase == "invalid":
            try:
                runtime._save_checkpoint_payload(source)
            except ValueError as exc:
                error = str(exc)
            else:
                raise AssertionError("invalid rank-local state should reject checkpoint export")
            (root / f"rank-{rank}.json").write_text(json.dumps({"error": error}))
            return

        publication = runtime._save_checkpoint_payload(source)
        assert (publication is not None) is (rank == 0)
        control_payload = runtime.checkpoint_manager.load_step(1)
        assert control_payload is not None
        checkpoint = runtime.checkpoint_manager.load_weights_bytes(1)
        assert checkpoint is not None
        payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
        assert payload["data_state"]["schema_version"] == 2

        target, target_sampler = _adapter(rank, cursor=0)
        restore_runtime = _CheckpointRuntime(root / "checkpoints", target)
        restore = restore_runtime._prepare_torch_restore(control_payload, restored_step=1)
        assert restore is not None
        restore()
        record = {
            "rank": rank,
            "schema_version": payload["data_state"]["schema_version"],
            "saved_rank_cursors": [json.loads(state)["cursor"] for state in payload["data_state"]["rank_states"]],
            "restored_cursor": target_sampler.cursor,
            "checkpoint_steps": runtime.checkpoint_manager.list_steps(),
        }
        (root / f"rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


def _spawn_bounded(worker, args) -> None:
    context = mp.spawn(worker, args=args, nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 90
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("distributed data-state workers did not finish within 90 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_checkpoint_gathers_and_restores_rank_local_data_state(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "valid"))
    records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]

    assert [record["restored_cursor"] for record in records] == [3, 4]
    assert all(record["schema_version"] == 2 for record in records)
    assert all(record["saved_rank_cursors"] == [3, 4] for record in records)
    assert all(record["checkpoint_steps"] == [1] for record in records)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_checkpoint_rejects_any_invalid_rank_state_on_all_ranks(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "invalid"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1]
    assert "rank 1: ValueError: sampler cursor is invalid" in errors[0]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_checkpoint_synchronizes_rank_local_snapshot_failures(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "snapshot_failure"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1]
    assert "rank 1: RuntimeError: rank-local model snapshot failed" in errors[0]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_checkpoint_synchronizes_writer_serialization_failure(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "serialization_failure"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1]
    assert "rank 0: RuntimeError: rank-zero checkpoint serialization failed" in errors[0]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_checkpoint_synchronizes_writer_persistence_failure(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "persistence_failure"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1]
    assert "rank 0: OSError: rank-zero checkpoint persistence failed" in errors[0]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_runtime_synchronizes_writer_publication_failure(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "runtime_publication_failure"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert "rank-zero checkpoint publication failed" in errors[0]
    assert "Checkpoint publication failed on the writer rank" in errors[1]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_runtime_skips_checkpoint_when_any_rank_is_not_ready(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "checkpoint_not_ready"))
    records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]

    assert records == [{"skipped": True}, {"skipped": True}]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_runtime_synchronizes_rank_local_readiness_errors(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "readiness_error"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1] == "Distributed checkpoint readiness check failed"


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_runtime_synchronizes_async_worker_readiness_errors(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "async_readiness_error"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1] == "Distributed async checkpoint readiness check failed"


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_runtime_skips_when_async_worker_reports_unready(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "async_not_ready"))
    records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]

    assert records == [{"skipped": True}, {"skipped": True}]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_rng_preflight_rejects_one_rank_schema_error_without_mutating_models(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "invalid_rng"))
    errors = [json.loads((tmp_path / f"rank-{rank}.json").read_text())["error"] for rank in range(2)]

    assert errors[0] == errors[1]
    assert "rank 1: ValueError: Distributed restore requires rank-local PyTorch RNG state schema 3" in errors[0]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_data_and_rng_state_resume_matches_the_next_native_optimizer_update(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path), "trajectory"))
    records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]

    for rank, record in enumerate(records):
        assert record["reference_next_index"] == rank + 2
        assert record["resumed_next_index"] == record["reference_next_index"]
        assert record["reference_cursor"] == record["resumed_cursor"] == 2
        assert record["rng_schema_version"] == 3
        assert record["resumed_loss"] == pytest.approx(record["reference_loss"], rel=1e-6, abs=1e-7)
        for name, values in record["reference"]["parameters"].items():
            assert record["resumed"]["parameters"][name] == pytest.approx(values, rel=1e-6, abs=1e-7)
        for resumed_momentum, reference_momentum in zip(
            record["resumed"]["momentum"], record["reference"]["momentum"], strict=True
        ):
            assert resumed_momentum == pytest.approx(reference_momentum, rel=1e-6, abs=1e-7)
        assert record["resumed"]["learning_rates"] == record["reference"]["learning_rates"]

    for name, values in records[0]["resumed"]["parameters"].items():
        assert records[1]["resumed"]["parameters"][name] == pytest.approx(values, rel=1e-6, abs=1e-7)
