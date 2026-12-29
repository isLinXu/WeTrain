"""PyTorch runtime adapter — adapts real PyTorch components into a WeTrain step function."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.utils.data import DataLoader, IterableDataset

from ..core.execution import DeepSpeedZeROConfig, ExecutionConfig
from ..governance.capabilities import ActionCapability, BackendCapabilities
from ..governance.control_validation import normalize_native_control_value
from ..ops.learning_rate import normalize_learning_rate, set_group_learning_rate_values
from .data_state import DataStateProvider
from .loss_strategy import DefaultLossStrategy, LossStrategy
from .torch_distributed import TorchDistributedMixin
from .torch_loss import TorchLossMixin
from .torch_mutations import TorchMutationMixin
from .torch_step import TorchStepMixin
from .torch_utils import SampleWeightFn


@dataclass
class TorchComponents:
    """Concrete PyTorch training components for a WeTrain experiment."""

    model: nn.Module
    optimizer: Optimizer
    dataloader: DataLoader[Any]
    loss_fn: nn.Module
    scheduler: Any | None = None
    device: str = "cpu"
    use_amp: bool = False
    use_compile: bool = False
    compile_backend: str | None = None
    execution: ExecutionConfig | None = None
    sample_weight_fn: SampleWeightFn | None = None
    loss_strategy: LossStrategy | None = None
    min_lr: float = 0.0
    auxiliary_loss_weights: dict[str, float] | None = None
    auxiliary_loss_default_weight: float = 1.0
    checkpoint_factories: dict[str, Callable[..., Any]] | None = None
    data_state_provider: DataStateProvider | None = None
    capture_rng_state: bool = False
    max_grad_norm: float | None = None
    replay_worker_rng_state: bool = False


class TorchRuntimeAdapter(
    TorchLossMixin,
    TorchStepMixin,
    TorchMutationMixin,
    TorchDistributedMixin,
):
    """Adapts real PyTorch components into a WeTrain step function."""

    def __init__(self, components: TorchComponents) -> None:
        self.components = components
        self.device = torch.device(components.device)
        self.components.model.to(self.device)
        self._iterator = None
        self._optimizer_class = components.optimizer.__class__
        self._optimizer_defaults = dict(components.optimizer.defaults)
        self._scheduler_class = components.scheduler.__class__ if components.scheduler is not None else None
        if isinstance(components.scheduler, torch.optim.lr_scheduler.StepLR):
            components.scheduler.gamma = normalize_native_control_value(
                "adjust_scheduler_gamma", components.scheduler.gamma
            )
        self._scheduler_defaults = self._extract_scheduler_init_kwargs(components.scheduler)
        self._active_adapters: dict[str, dict[str, float | int]] = {}
        self._difficulty_scale = 1.0
        self._hard_sample_weight = 1.0
        self.components.max_grad_norm = self._validate_max_grad_norm(self.components.max_grad_norm)
        self._last_inputs_are_floating: bool | None = None
        self._loss_strategy: LossStrategy = components.loss_strategy or DefaultLossStrategy()
        self._amp_enabled = bool(components.use_amp and self.device.type in {"cuda", "cpu"})
        self._compile_enabled = False
        self._compile_backend = components.compile_backend
        self._compile_requested = components.use_compile
        self._amp_requested = components.use_amp
        self.execution = components.execution or ExecutionConfig()
        self._sync_metrics = bool(getattr(self.execution, "sync_metrics", True))
        self._distributed_supported = False
        self._distributed_fallback_reason: str | None = None
        if self.components.max_grad_norm is not None and (
            self.execution.mode in {"fsdp", "deepspeed_zero"} or self.execution.world_size > 1
        ):
            raise ValueError("max_grad_norm currently requires single-process, non-sharded Managed Torch execution")
        self._validate_data_state_provider()
        self._gc_enabled = False
        self._maybe_compile_model()
        self._maybe_enable_gradient_checkpointing()
        self._dist_init_file: Path | None = None
        self._deepspeed_accelerator_before: Any | None = None
        self._maybe_enable_distributed()
        self._validate_rng_state_configuration()
        if self.components.max_grad_norm is not None and not self._supports_runtime_grad_clipping():
            raise ValueError("max_grad_norm currently requires single-process, non-sharded Managed Torch execution")
        self._maybe_wrap_dataloader_for_distributed()
        self._validate_worker_rng_replay_configuration()
        self._restart_dataloader_iterator()

    def _maybe_wrap_dataloader_for_distributed(self) -> None:
        """Ensure non-spec dataloaders shard when a process group is active."""
        from .torch_utils import maybe_wrap_distributed_dataloader

        wrapped = maybe_wrap_distributed_dataloader(
            self.components.dataloader,
            self.execution,
            enabled=bool(self._distributed_supported),
        )
        if wrapped is self.components.dataloader:
            return
        self.components.dataloader = wrapped

    def _enforce_learning_rate_floor(self) -> None:
        """Keep optimizer and scheduler updates above the runtime LR floor."""
        floor = max(0.0, float(self.components.min_lr))
        groups = self.components.optimizer.param_groups
        applied_lrs = [max(floor, normalize_learning_rate(group["lr"])) for group in groups]
        set_group_learning_rate_values(groups, applied_lrs)
        if self.components.scheduler is not None and hasattr(self.components.scheduler, "_last_lr"):
            self.components.scheduler._last_lr = list(applied_lrs)

    def _mutable_model(self) -> nn.Module:
        if isinstance(self.components.model, DDP):
            return cast(nn.Module, self.components.model.module)
        if self._is_fsdp_model():
            return cast(nn.Module, self.components.model.module)
        if self._is_deepspeed_model():
            return cast(nn.Module, self.components.model.module)
        return self.components.model

    def _wrap_deepspeed_zero(self) -> None:
        """Wrap the model and optimizer with DeepSpeed ZeRO."""
        import os

        import deepspeed

        # DeepSpeed auto-detects MPS on macOS even when WeTrain was configured
        # for CPU. Align its process-wide accelerator with the explicit runtime
        # device before initialization so collectives use a supported backend.
        if self.device.type == "cpu":
            from deepspeed.accelerator import get_accelerator, set_accelerator
            from deepspeed.accelerator.cpu_accelerator import CPU_Accelerator

            current_accelerator = get_accelerator()
            if current_accelerator.device_name() != "cpu":
                self._deepspeed_accelerator_before = current_accelerator
                set_accelerator(CPU_Accelerator())
            # Some macOS wheels do not populate DeepSpeed's optional shared
            # memory op compatibility map after switching accelerators.
            # Marking the optional op unavailable lets DeepSpeed use torch.distributed
            # collectives without attempting a missing extension.
            ops = getattr(deepspeed, "ops", None)
            compatible_ops = getattr(ops, "__compatible_ops__", None)
            if isinstance(compatible_ops, dict):
                compatible_ops.setdefault("deepspeed_shm_comm", False)

        zero_config = self.execution.deepspeed_zero_config or DeepSpeedZeROConfig()
        ds_config = zero_config.to_deepspeed_config()
        if "LOCAL_RANK" not in os.environ:
            os.environ["LOCAL_RANK"] = str(self.execution.rank)
        try:
            self.components.model, self.components.optimizer, *_ = deepspeed.initialize(
                model=self.components.model,
                optimizer=self.components.optimizer,
                config=ds_config,
                dist_init_required=False,
            )
        except Exception:
            self._restore_deepspeed_accelerator()
            raise
        # DeepSpeed may move the model to a different device (e.g. MPS on macOS)
        actual_device = next(self.components.model.parameters()).device
        self.device = actual_device

    def _restore_deepspeed_accelerator(self) -> None:
        previous = self._deepspeed_accelerator_before
        if previous is None:
            return
        try:
            from deepspeed.accelerator import set_accelerator

            set_accelerator(previous)
        finally:
            self._deepspeed_accelerator_before = None

    def _is_deepspeed_model(self) -> bool:
        """Check if the model is wrapped with DeepSpeed ZeRO."""
        model = self.components.model
        return type(model).__name__ == "DeepSpeedEngine"

    def weights_sidecar_path(self, checkpoint_json: Path) -> Path:
        """Path for the torch weights sidecar next to a JSON checkpoint."""
        return checkpoint_json.with_name(f"{checkpoint_json.stem}.weights.pt")

    def _is_checkpoint_writer_rank(self) -> bool:
        if not self._distributed_active():
            return True
        return int(self.execution.rank) == 0

    def _model_state_dict_for_checkpoint(self) -> dict[str, Any]:
        """Collect a full (unsharded) model state_dict.

        FSDP / ZeRO-3 gathers are collective — every rank must enter this path
        even when only rank 0 persists the resulting bytes.
        """
        model = self.components.model
        if self._is_fsdp_model():
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                state = model.state_dict()
            return state if self._is_checkpoint_writer_rank() else {}
        if self._is_deepspeed_model():
            zero_config = self.execution.deepspeed_zero_config
            stage = int(getattr(zero_config, "stage", 0) or 0)
            if stage >= 3 and hasattr(model, "_zero3_consolidated_16bit_state_dict"):
                state = model._zero3_consolidated_16bit_state_dict()
                return cast(dict[str, Any], state if self._is_checkpoint_writer_rank() else {})
            module = getattr(model, "module", model)
            return cast(dict[str, Any], module.state_dict())
        return self._mutable_model().state_dict()

    def _load_model_state_dict(self, model_state: dict[str, Any]) -> None:
        model = self.components.model
        if self._is_fsdp_model():
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            # Each rank restores the full sidecar independently (shared storage
            # or local file). Avoid rank0_only so non-writers can load too.
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                model.load_state_dict(model_state)
            return
        if self._is_deepspeed_model():
            module = getattr(model, "module", model)
            module.load_state_dict(model_state)
            return
        self._mutable_model().load_state_dict(model_state)

    def _optimizer_state_dict_for_checkpoint(self) -> dict[str, Any] | None:
        """Optimizer state is skipped when ZeRO shards it (stage >= 2)."""
        if self._is_deepspeed_model():
            zero_config = self.execution.deepspeed_zero_config
            stage = int(getattr(zero_config, "stage", 0) or 0)
            if stage >= 2:
                return None
        optimizer_state: dict[str, Any] = self.components.optimizer.state_dict()
        if not isinstance(optimizer_state, dict):
            raise ValueError("Optimizer checkpoint export must return a state dictionary")
        return optimizer_state

    def _local_weights_payload(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        from .torch_checkpoint import native_contract

        worker_epoch_replay = (
            self._capture_worker_epoch_replay_state() if self.components.replay_worker_rng_state else None
        )
        optimizer_state = self._optimizer_state_dict_for_checkpoint()
        contract = native_contract(self)
        payload: dict[str, Any] = {
            "model": self._model_state_dict_for_checkpoint(),
            "optimizer": optimizer_state,
            "optimizer_sharded": optimizer_state is None and self._is_deepspeed_model(),
            "scheduler": (
                self.components.scheduler.state_dict() if self.components.scheduler is not None else None
            ),
            "active_adapters": contract["adapters"],
            "difficulty_scale": self._difficulty_scale,
            "hard_sample_weight": self._hard_sample_weight,
            "max_grad_norm": self.components.max_grad_norm,
            "native_contract": contract,
        }
        return payload, worker_epoch_replay

    def _weights_payload(self) -> dict[str, Any]:
        if self._distributed_active():
            try:
                payload, worker_epoch_replay = self._local_weights_payload()
                local_record: dict[str, Any] = {"ok": True}
            except Exception as exc:
                payload = {}
                worker_epoch_replay = None
                local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            records = self._gather_rank_records(local_record)
            self._raise_distributed_record_errors(records, "checkpoint state preparation")
        else:
            payload, worker_epoch_replay = self._local_weights_payload()

        provider = self.components.data_state_provider
        if provider is not None or self._distributed_active():
            data_state = self._export_data_state(provider)
            if data_state is not None:
                payload["data_state"] = data_state
        if worker_epoch_replay is not None:
            payload["worker_epoch_replay"] = worker_epoch_replay
        if self.components.capture_rng_state:
            payload["torch_rng_state"] = self._export_torch_rng_state()
        return payload

    def _validate_worker_rng_replay_configuration(self) -> None:
        if not self.components.replay_worker_rng_state:
            return
        if self.execution.world_size > 1 or self._distributed_active():
            raise ValueError("replay_worker_rng_state currently requires one process")
        if not self.components.capture_rng_state:
            raise ValueError("replay_worker_rng_state requires capture_rng_state=True")
        if self.components.data_state_provider is None:
            raise ValueError("replay_worker_rng_state requires data_state_provider to validate dataset identity")
        loader = self.components.dataloader
        if int(getattr(loader, "num_workers", 0) or 0) <= 0:
            raise ValueError("replay_worker_rng_state requires DataLoader(num_workers>0)")
        if bool(getattr(loader, "persistent_workers", False)):
            raise ValueError("replay_worker_rng_state requires persistent_workers=False")
        if isinstance(loader.dataset, IterableDataset):
            raise ValueError("replay_worker_rng_state currently requires a finite map-style Dataset")
        generator = getattr(loader, "generator", None)
        if not isinstance(generator, torch.Generator):
            raise ValueError("replay_worker_rng_state requires an explicit DataLoader generator")
        if generator.device.type != "cpu":
            raise ValueError("replay_worker_rng_state currently requires a CPU DataLoader generator")
        if getattr(loader, "in_order", True) is False:
            raise ValueError("replay_worker_rng_state requires DataLoader(in_order=True)")
        try:
            batches_per_epoch = len(loader)
        except (TypeError, ValueError) as exc:
            raise ValueError("replay_worker_rng_state requires a sized DataLoader") from exc
        if batches_per_epoch <= 0:
            raise ValueError("replay_worker_rng_state requires at least one batch per epoch")

    def _capture_worker_epoch_replay_state(self) -> dict[str, Any]:
        self._validate_worker_rng_replay_configuration()
        loader = self.components.dataloader
        batches_per_epoch = len(loader)
        if self._completed_batches_in_iterator != batches_per_epoch:
            raise ValueError(
                "worker RNG replay checkpoints are only valid after the final batch of a DataLoader epoch"
            )
        generator = loader.generator
        assert generator is not None
        return {
            "schema_version": 1,
            "num_workers": int(loader.num_workers),
            "batches_per_epoch": batches_per_epoch,
            "sampler_epoch": int(self._sampler_epoch),
            "dataloader_generator_state": generator.get_state().clone().cpu(),
        }

    def checkpoint_ready(self) -> bool:
        """Whether the current step is a valid checkpoint boundary for this backend."""
        if not self.components.replay_worker_rng_state:
            return True
        return self._completed_batches_in_iterator == len(self.components.dataloader)

    def _validate_rng_state_configuration(self) -> None:
        if not self.components.capture_rng_state:
            return
        process_group_world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        if self._distributed_active():
            if self.execution.mode != "ddp" or not isinstance(self.components.model, DDP):
                raise ValueError("distributed capture_rng_state currently supports DDP only")
            if process_group_world_size != self.execution.world_size:
                raise ValueError("capture_rng_state requires execution world_size to match the process group")
            if torch.distributed.get_rank() != self.execution.rank:
                raise ValueError("capture_rng_state requires execution rank to match the process group")
        elif self.execution.world_size > 1 or process_group_world_size > 1:
            raise ValueError("capture_rng_state currently requires one process or an active DDP process group")
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("capture_rng_state supports CPU and CUDA devices only")

    def _capture_torch_rng_state(self) -> dict[str, Any]:
        self._validate_rng_state_configuration()
        device_state = torch.cuda.get_rng_state(self.device).cpu() if self.device.type == "cuda" else None
        numpy_state = self._capture_numpy_rng_state()
        return {
            "schema_version": 2,
            "device_type": self.device.type,
            "cpu_state": torch.get_rng_state().clone(),
            "device_state": device_state,
            "python_state": random.getstate(),
            "numpy_available": numpy_state is not None,
            "numpy_state": numpy_state,
        }

    def _export_torch_rng_state(self) -> dict[str, Any]:
        try:
            local_record: dict[str, Any] = {"ok": True, "state": self._capture_torch_rng_state()}
        except Exception as exc:
            local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        records = self._gather_rank_records(local_record)
        self._raise_distributed_record_errors(records, "PyTorch RNG capture")
        if self._distributed_active():
            return {
                "schema_version": 3,
                "world_size": len(records),
                "rank_states": [record["state"] for record in records],
            }
        return cast(dict[str, Any], records[0]["state"])

    @staticmethod
    def _numpy_random_module() -> Any | None:
        try:
            import numpy as np
        except ImportError:
            return None
        return np

    @classmethod
    def _capture_numpy_rng_state(cls) -> dict[str, Any] | None:
        numpy = cls._numpy_random_module()
        if numpy is None:
            return None
        algorithm, keys, position, has_gauss, cached_gaussian = numpy.random.get_state()
        return {
            "algorithm": str(algorithm),
            "keys": [int(value) for value in keys],
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        }

    @staticmethod
    def _validate_python_rng_state(state: Any) -> tuple[Any, ...]:
        if not isinstance(state, (tuple, list)) or len(state) != 3:
            raise ValueError("Checkpoint Python RNG state has an unsupported format")
        version, internal_state, gaussian = state
        if type(version) is not int or not isinstance(internal_state, (tuple, list)):
            raise ValueError("Checkpoint Python RNG state has an unsupported format")
        if any(type(value) is not int for value in internal_state):
            raise ValueError("Checkpoint Python RNG state contains invalid state values")
        if gaussian is not None and (
            isinstance(gaussian, bool)
            or not isinstance(gaussian, (int, float))
            or not math.isfinite(float(gaussian))
        ):
            raise ValueError("Checkpoint Python RNG state contains an invalid Gaussian cache")
        normalized = (version, tuple(internal_state), gaussian)
        try:
            random.Random().setstate(normalized)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Checkpoint Python RNG state is invalid") from exc
        return normalized

    @classmethod
    def _validate_numpy_rng_state(cls, state: Any) -> dict[str, Any] | None:
        if state is None:
            return None
        if not isinstance(state, dict):
            raise ValueError("Checkpoint NumPy RNG state has an unsupported format")
        algorithm = state.get("algorithm")
        keys = state.get("keys")
        position = state.get("position")
        has_gauss = state.get("has_gauss")
        cached_gaussian = state.get("cached_gaussian")
        if not isinstance(algorithm, str) or not isinstance(keys, (tuple, list)) or len(keys) != 624:
            raise ValueError("Checkpoint NumPy RNG state has an unsupported format")
        if any(type(value) is not int or value < 0 or value > 0xFFFFFFFF for value in keys):
            raise ValueError("Checkpoint NumPy RNG state contains invalid keys")
        if type(position) is not int or not 0 <= position <= 624:
            raise ValueError("Checkpoint NumPy RNG state contains an invalid position")
        if type(has_gauss) is not int or has_gauss not in {0, 1}:
            raise ValueError("Checkpoint NumPy RNG state contains an invalid Gaussian flag")
        if (
            isinstance(cached_gaussian, bool)
            or not isinstance(cached_gaussian, (int, float))
            or not math.isfinite(float(cached_gaussian))
        ):
            raise ValueError("Checkpoint NumPy RNG state contains an invalid Gaussian cache")
        numpy = cls._numpy_random_module()
        if numpy is None:
            raise ValueError("Checkpoint requires NumPy to restore its captured RNG state")
        normalized = {
            "algorithm": algorithm,
            "keys": [int(value) for value in keys],
            "position": position,
            "has_gauss": has_gauss,
            "cached_gaussian": float(cached_gaussian),
        }
        try:
            probe = numpy.random.RandomState()
            probe.set_state(
                (
                    normalized["algorithm"],
                    numpy.asarray(normalized["keys"], dtype=numpy.uint32),
                    normalized["position"],
                    normalized["has_gauss"],
                    normalized["cached_gaussian"],
                )
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Checkpoint NumPy RNG state is invalid") from exc
        return normalized

    def _validate_torch_rng_state_payload(self, saved: dict[str, Any]) -> dict[str, Any]:
        schema_version = saved.get("schema_version")
        if type(schema_version) is not int or schema_version not in {1, 2}:
            raise ValueError("Unsupported PyTorch RNG state schema")
        if saved.get("device_type") != self.device.type:
            raise ValueError("Checkpoint PyTorch RNG device type does not match the runtime")

        def valid_rng_tensor(value: Any) -> bool:
            return (
                isinstance(value, torch.Tensor)
                and value.dtype == torch.uint8
                and value.ndim == 1
                and value.numel() > 0
            )

        if not valid_rng_tensor(saved.get("cpu_state")):
            raise ValueError("Checkpoint CPU RNG state must be a non-empty uint8 tensor")
        device_state = saved.get("device_state")
        if self.device.type == "cuda":
            if not valid_rng_tensor(device_state):
                raise ValueError("Checkpoint CUDA RNG state must be a non-empty uint8 tensor")
        elif device_state is not None:
            raise ValueError("CPU RNG checkpoints must not contain a device RNG state")
        if schema_version == 2:
            saved = dict(saved)
            saved["python_state"] = self._validate_python_rng_state(saved.get("python_state"))
            numpy_available = saved.get("numpy_available")
            numpy_state = saved.get("numpy_state")
            if type(numpy_available) is not bool or numpy_available != (numpy_state is not None):
                raise ValueError("Checkpoint NumPy RNG state presence flag does not match its payload")
            saved["numpy_state"] = self._validate_numpy_rng_state(numpy_state)
        self._validate_rng_state_configuration()
        return saved

    def _decode_torch_rng_state(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        state: dict[str, Any] | None = None
        local_record: dict[str, Any]
        try:
            if not self.components.capture_rng_state:
                if "torch_rng_state" in payload:
                    raise ValueError("Checkpoint contains PyTorch RNG state; configure capture_rng_state=True")
                local_record = {"ok": True}
            else:
                saved = payload.get("torch_rng_state")
                if not isinstance(saved, dict):
                    raise ValueError("Checkpoint is missing PyTorch RNG state required by capture_rng_state")
                schema_version = saved.get("schema_version")
                if self._distributed_active():
                    world_size = torch.distributed.get_world_size()
                    rank = torch.distributed.get_rank()
                    rank_states = saved.get("rank_states")
                    if (
                        type(schema_version) is not int
                        or schema_version != 3
                        or type(saved.get("world_size")) is not int
                    ):
                        raise ValueError("Distributed restore requires rank-local PyTorch RNG state schema 3")
                    if (
                        saved["world_size"] != world_size
                        or not isinstance(rank_states, list)
                        or len(rank_states) != world_size
                    ):
                        raise ValueError("Checkpoint PyTorch RNG world_size does not match the process group")
                    local_state = rank_states[rank]
                    if not isinstance(local_state, dict) or local_state.get("schema_version") != 2:
                        raise ValueError("Checkpoint rank-local PyTorch RNG state is invalid")
                else:
                    if type(schema_version) is not int or schema_version not in {1, 2}:
                        raise ValueError("Distributed PyTorch RNG state requires the matching DDP process group")
                    local_state = saved
                state = self._validate_torch_rng_state_payload(local_state)
                local_record = {"ok": True}
        except Exception as exc:
            local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        if self._distributed_active():
            records = self._gather_rank_records(local_record)
            self._raise_distributed_record_errors(records, "PyTorch RNG state validation")
        elif not local_record["ok"]:
            raise ValueError(f"PyTorch RNG state validation failed: {local_record['error']}")
        return state

    def _decode_worker_epoch_replay_state(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.components.replay_worker_rng_state:
            if "worker_epoch_replay" in payload:
                raise ValueError(
                    "Checkpoint contains worker epoch replay state; configure replay_worker_rng_state=True"
                )
            return None
        saved = payload.get("worker_epoch_replay")
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint is missing worker epoch replay state required by this runtime")
        if type(saved.get("schema_version")) is not int or saved["schema_version"] != 1:
            raise ValueError("Unsupported worker epoch replay state schema")
        self._validate_worker_rng_replay_configuration()
        loader = self.components.dataloader
        if type(saved.get("num_workers")) is not int or saved["num_workers"] != loader.num_workers:
            raise ValueError("Checkpoint worker count does not match the DataLoader")
        try:
            batches_per_epoch = len(loader)
        except (TypeError, ValueError) as exc:
            raise ValueError("replay_worker_rng_state requires a sized DataLoader") from exc
        if (
            type(saved.get("batches_per_epoch")) is not int
            or saved["batches_per_epoch"] != batches_per_epoch
        ):
            raise ValueError("Checkpoint DataLoader epoch length does not match the runtime")
        sampler_epoch = saved.get("sampler_epoch")
        if type(sampler_epoch) is not int or sampler_epoch < 0:
            raise ValueError("Checkpoint worker sampler epoch is invalid")
        generator_state = saved.get("dataloader_generator_state")
        if (
            not isinstance(generator_state, torch.Tensor)
            or generator_state.dtype != torch.uint8
            or generator_state.ndim != 1
            or generator_state.numel() == 0
        ):
            raise ValueError("Checkpoint DataLoader generator state must be a non-empty uint8 tensor")
        try:
            probe = torch.Generator(device="cpu")
            probe.set_state(generator_state.detach().cpu())
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("Checkpoint DataLoader generator state is invalid") from exc
        return {
            "schema_version": 1,
            "num_workers": loader.num_workers,
            "batches_per_epoch": batches_per_epoch,
            "sampler_epoch": sampler_epoch,
            "dataloader_generator_state": generator_state.detach().cpu(),
        }

    @staticmethod
    def _validate_max_grad_norm(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("max_grad_norm must be a finite non-negative number")
        try:
            normalized = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_grad_norm must be a finite non-negative number") from exc
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError("max_grad_norm must be a finite non-negative number")
        return normalized

    def _supports_runtime_grad_clipping(self) -> bool:
        return (
            not self._is_fsdp_model()
            and not self._is_deepspeed_model()
            and self.execution.world_size == 1
            and (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_world_size() == 1
            )
            and not self._distributed_active()
        )

    def control_capabilities(self) -> BackendCapabilities:
        """Expose only Managed Torch actions with a concrete execution path."""
        sharded = self._is_fsdp_model() or self._is_deepspeed_model()
        distributed_wrapped = self._distributed_active() or isinstance(self.components.model, DDP)
        structural_mutations = not sharded and not distributed_wrapped and not self._compile_enabled
        linear_targets = any(isinstance(module, nn.Linear) for module in self._mutable_model().modules())
        active_adapters = bool(self._active_adapters)
        scheduler_supported = (
            isinstance(self.components.scheduler, torch.optim.lr_scheduler.StepLR) and not sharded
        )

        def capability(
            action: str, supported: bool, target: str, reason: str = "", *, verification: str = "declared"
        ) -> ActionCapability:
            write_point = (
                "before_next_managed_step"
                if supported and action not in {"persist_memory", "record_report", "stop_training", "early_stop"}
                else "unspecified"
            )
            return ActionCapability(
                action,
                supported,
                target if supported else "none",
                reason if not supported else "",
                verification,
                write_point,
            )

        actions = (
            capability("adjust_learning_rate", bool(self.components.optimizer.param_groups),
                       "optimizer.param_groups", "No optimizer parameter groups are bound"),
            capability("switch_optimizer", not sharded, "torch.optimizer", "Optimizer replacement is unsupported by the sharded engine"),
            capability("adjust_scheduler_gamma", scheduler_supported, "torch.StepLR.gamma",
                       "Only an active StepLR exposes a mutable gamma"),
            capability("freeze_modules", structural_mutations, "torch.nn.Parameter.requires_grad",
                       "Structural mutation is unsupported for compiled or sharded models"),
            capability("unfreeze_modules", structural_mutations, "torch.nn.Parameter.requires_grad",
                       "Structural mutation is unsupported for compiled or sharded models"),
            capability("inject_lora", structural_mutations and linear_targets, "torch.nn.Linear",
                       "LoRA injection requires an uncompiled, unsharded model with Linear modules"),
            capability("remove_lora", structural_mutations and active_adapters, "torch.LoRALinear",
                       "No removable LoRA adapters are active or the model is compiled/sharded"),
            capability("set_data_curriculum", self._last_inputs_are_floating is True, "torch.float_inputs",
                       "Managed input scaling requires a previously observed floating-point input"),
            capability("set_hard_sample_weight", True, "torch.loss.sample_weights"),
            capability("adjust_max_grad_norm", self._supports_runtime_grad_clipping(), "torch.gradient_clip_norm",
                       "Gradient clipping currently requires single-process, non-sharded Managed Torch execution"),
            capability("adjust_kl_coefficient", False, "none",
                       "No managed KL-loss binding is configured; control-state changes would not affect training"),
            capability("adjust_entropy_coefficient", False, "none",
                       "No managed entropy-loss binding is configured; control-state changes would not affect training"),
            capability("adjust_data_weights", False, "none",
                       "No managed dataset-weight provider is configured"),
            capability("restore_checkpoint", True, "runtime.checkpoint_manager"),
            capability("persist_memory", True, "runtime.experiment_memory"),
            capability("record_report", True, "runtime.run_report"),
            capability("stop_training", True, "BridgeStepResult.should_stop", verification="cooperative"),
            capability("early_stop", True, "BridgeStepResult.should_stop", verification="cooperative"),
        )
        return BackendCapabilities(
            "managed-torch",
            actions,
            loop_owner="wetrain",
            checkpoint_owner="wetrain",
            observed_fields=(
                "metrics.*",
                "optimization.*",
                "representation.*",
                "runtime.*",
                "data.*",
                "diagnostics.*",
            ),
            stop_contract="WeTrain stops its managed loop after the step result requests stop",
            recovery_contract=(
                "Restore through the WeTrain checkpoint manager; configured native model, optimizer, "
                "scheduler, data-state and supported RNG state are restored together"
            ),
        )

    def control_state_snapshot(self) -> dict[str, Any]:
        return {"max_grad_norm": self.components.max_grad_norm}

    def restore_control_state(self, snapshot: dict[str, Any]) -> None:
        if not isinstance(snapshot, dict) or "max_grad_norm" not in snapshot:
            raise ValueError("Managed Torch control-state snapshot is invalid")
        value = self._validate_max_grad_norm(snapshot["max_grad_norm"])
        if value is not None and not self._supports_runtime_grad_clipping():
            raise ValueError("Cannot restore gradient clipping outside single-process, non-sharded Managed Torch")
        self.components.max_grad_norm = value

    def _restore_torch_rng_state(self, state: dict[str, Any] | None) -> None:
        if state is None:
            return
        torch.set_rng_state(state["cpu_state"].detach().cpu())
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["device_state"].detach().cpu(), self.device)
        if state.get("schema_version") == 2:
            random.setstate(state["python_state"])
            numpy_state = state["numpy_state"]
            if numpy_state is not None:
                numpy = self._numpy_random_module()
                if numpy is None:
                    raise ValueError("Checkpoint requires NumPy to restore its captured RNG state")
                numpy.random.set_state(
                    (
                        numpy_state["algorithm"],
                        numpy.asarray(numpy_state["keys"], dtype=numpy.uint32),
                        numpy_state["position"],
                        numpy_state["has_gauss"],
                        numpy_state["cached_gaussian"],
                    )
                )

    def _validate_data_state_provider(self) -> None:
        provider = self.components.data_state_provider
        if provider is None:
            return
        if not all(
            callable(getattr(provider, method, None))
            for method in ("state_dict", "validate_state_dict", "load_state_dict")
        ):
            raise TypeError(
                "data_state_provider must implement state_dict(), validate_state_dict(state), "
                "and load_state_dict(state)"
            )
        if (
            int(getattr(self.components.dataloader, "num_workers", 0) or 0) != 0
            and not self.components.replay_worker_rng_state
        ):
            raise ValueError(
                "data_state_provider requires DataLoader(num_workers=0) unless replay_worker_rng_state=True"
            )
        if self.execution.world_size > 1 and self.execution.mode in {"fsdp", "deepspeed_zero"}:
            raise ValueError(
                "distributed data_state_provider currently supports DDP only; FSDP and DeepSpeed are unsupported"
            )
        if self._distributed_active():
            process_group_world_size = torch.distributed.get_world_size()
            process_group_rank = torch.distributed.get_rank()
            if self.execution.mode != "ddp" or not isinstance(self.components.model, DDP):
                raise ValueError("distributed data_state_provider currently supports DDP only")
            if process_group_world_size != self.execution.world_size or process_group_rank != self.execution.rank:
                raise ValueError("data_state_provider requires execution rank/world_size to match the process group")

    def _gather_rank_records(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        if not self._distributed_active():
            return [record]
        gathered: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, record)
        if not all(isinstance(item, dict) for item in gathered):
            raise ValueError("Distributed data state exchange returned an invalid record")
        return cast(list[dict[str, Any]], gathered)

    @staticmethod
    def _raise_distributed_record_errors(records: list[dict[str, Any]], operation: str) -> None:
        errors = [
            f"rank {rank}: {record['error']}"
            for rank, record in enumerate(records)
            if not record.get("ok", False)
        ]
        if errors:
            raise ValueError(f"{operation} failed (" + "; ".join(errors) + ")")

    def _export_data_state(self, provider: DataStateProvider | None) -> dict[str, Any] | None:
        provider_present = provider is not None
        try:
            if provider is None:
                local_record: dict[str, Any] = {"ok": True, "provider_present": False}
            else:
                self._validate_data_state_provider()
                state = provider.state_dict()
                encoded_state = self._encode_data_state(state)
                provider.validate_state_dict(state)
                local_record = {"ok": True, "provider_present": True, "state_json": encoded_state}
        except Exception as exc:
            local_record = {
                "ok": False,
                "provider_present": provider_present,
                "error": f"{type(exc).__name__}: {exc}",
            }

        records = self._gather_rank_records(local_record)
        self._raise_distributed_record_errors(records, "data_state_provider validation")
        providers_present = [record.get("provider_present") for record in records]
        if any(type(present) is not bool for present in providers_present):
            raise ValueError("Distributed data state exchange omitted provider presence")
        if any(present != providers_present[0] for present in providers_present[1:]):
            raise ValueError("a matching data_state_provider is required on every DDP rank")
        if not providers_present[0]:
            # A provider is optional when no rank tracks custom sampler/source
            # state. In that case native weight recovery uses the configured
            # sampler's regular epoch restart behavior.
            return None
        if self._distributed_active():
            return {
                "schema_version": 2,
                "world_size": len(records),
                "rank_states": [record["state_json"] for record in records],
            }
        return {"schema_version": 1, "state_json": records[0]["state_json"]}

    @staticmethod
    def _encode_data_state(state: Any) -> str:
        if not isinstance(state, dict):
            raise ValueError("data_state_provider.state_dict() must return a dictionary")

        def validate_json_value(value: Any, path: str) -> None:
            if value is None or isinstance(value, (str, bool, int)):
                return
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(f"data state contains a non-finite number at {path}")
                return
            if isinstance(value, list):
                for index, item in enumerate(value):
                    validate_json_value(item, f"{path}[{index}]")
                return
            if isinstance(value, dict) and all(isinstance(key, str) for key in value):
                for key, item in value.items():
                    validate_json_value(item, f"{path}.{key}")
                return
            raise ValueError(f"data state must contain only JSON-native values; unsupported value at {path}")

        validate_json_value(state, "data_state")
        try:
            return json.dumps(state, allow_nan=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("data_state_provider state must be JSON serializable") from exc

    def _decode_data_state(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        state: dict[str, Any] | None = None
        local_record: dict[str, Any]
        try:
            provider = self.components.data_state_provider
            if provider is None:
                if "data_state" in payload:
                    raise ValueError("Checkpoint contains data state; configure a matching data_state_provider")
                local_record = {"ok": True}
            else:
                self._validate_data_state_provider()
                saved = payload.get("data_state")
                if not isinstance(saved, dict):
                    raise ValueError("Checkpoint is missing data state required by data_state_provider")
                schema_version = saved.get("schema_version")
                if type(schema_version) is not int:
                    raise ValueError("Unsupported data state schema")
                if self._distributed_active():
                    world_size = torch.distributed.get_world_size()
                    rank = torch.distributed.get_rank()
                    rank_states = saved.get("rank_states")
                    if schema_version != 2 or type(saved.get("world_size")) is not int:
                        raise ValueError("Distributed restore requires rank-local data state schema 2")
                    if (
                        saved["world_size"] != world_size
                        or not isinstance(rank_states, list)
                        or len(rank_states) != world_size
                    ):
                        raise ValueError("Checkpoint data state world_size does not match the process group")
                    encoded = rank_states[rank]
                else:
                    if schema_version != 1:
                        raise ValueError("Distributed data state requires the matching DDP process group")
                    encoded = saved.get("state_json")
                if not isinstance(encoded, str):
                    raise ValueError("Checkpoint data state must contain JSON text")
                try:
                    decoded = json.loads(encoded)
                except json.JSONDecodeError as exc:
                    raise ValueError("Checkpoint data state is invalid JSON") from exc
                if not isinstance(decoded, dict):
                    raise ValueError("Checkpoint data state must decode to a dictionary")
                self._encode_data_state(decoded)
                provider.validate_state_dict(decoded)
                state = decoded
                local_record = {"ok": True}
        except Exception as exc:
            local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        if self._distributed_active():
            records = self._gather_rank_records(local_record)
            self._raise_distributed_record_errors(records, "data_state_provider validation")
        elif not local_record["ok"]:
            raise ValueError(f"data_state_provider failed validation: {local_record['error']}")
        return state

    def _restore_data_state(self, state: dict[str, Any] | None) -> None:
        provider = self.components.data_state_provider
        if provider is not None:
            assert state is not None
            try:
                provider.load_state_dict(state)
                local_record: dict[str, Any] = {"ok": True}
            except Exception as exc:
                local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if self._distributed_active():
                records = self._gather_rank_records(local_record)
                self._raise_distributed_record_errors(records, "data_state_provider restore")
            elif not local_record["ok"]:
                raise ValueError(f"data_state_provider restore failed: {local_record['error']}")

    def _restore_dataloader_iterator(
        self,
        worker_epoch_replay: dict[str, Any] | None,
    ) -> None:
        if worker_epoch_replay is None:
            self._restart_dataloader_iterator()
            return
        loader = self.components.dataloader
        generator = loader.generator
        assert generator is not None
        generator.set_state(worker_epoch_replay["dataloader_generator_state"])
        self._sampler_epoch = worker_epoch_replay["sampler_epoch"]
        self._restart_dataloader_iterator(advance_epoch=True)

    def export_checkpoint_weights(self) -> bytes | None:
        """All ranks participate; only the writer rank returns serialized bytes."""
        payload = self._weights_payload()
        is_writer = self._is_checkpoint_writer_rank()
        data: bytes | None = None
        local_record: dict[str, Any] = {"ok": True}
        if is_writer:
            try:
                data = self._serialize_checkpoint_payload(payload)
            except Exception as exc:
                if not self._distributed_active():
                    raise
                local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if self._distributed_active():
            records = self._gather_rank_records(local_record)
            self._raise_distributed_record_errors(records, "checkpoint serialization")
        return data

    @staticmethod
    def _serialize_checkpoint_payload(payload: dict[str, Any]) -> bytes:
        import io

        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def save_weights(self, path: Path) -> None:
        """Persist model / optimizer / scheduler weights beside a checkpoint.

        Active distributed ranks must call this method for the same path.
        """
        data = self.export_checkpoint_weights()
        local_record: dict[str, Any] = {"ok": True}
        if data is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            except Exception as exc:
                if not self._distributed_active():
                    raise
                local_record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if self._distributed_active():
            records = self._gather_rank_records(local_record)
            self._raise_distributed_record_errors(records, "checkpoint persistence")

    def save_weights_bytes(self) -> bytes:
        """Serialize model / optimizer / scheduler weights to raw bytes.

        Under an active process group this is a collective: non-writer ranks
        return empty bytes after participating in FSDP/ZeRO gather.
        """
        data = self.export_checkpoint_weights()
        return data if data is not None else b""

    def load_weights(self, path: Path, *, allow_legacy: bool = False) -> None:
        """Restore model / optimizer / scheduler weights from a sidecar file.

        In an active DDP process group, every rank must call this method for the
        same checkpoint so rank-local data/RNG preflight remains synchronized.
        """
        try:
            payload = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=self.device)
        self._apply_weights_payload(payload, source=str(path), allow_legacy=allow_legacy)

    def load_weights_bytes(self, data: bytes, *, allow_legacy: bool = False) -> None:
        """Restore weights from raw sidecar bytes.

        In an active DDP process group, every rank must pass the same
        checkpoint bytes so rank-local data/RNG preflight remains synchronized.
        """
        import io

        buffer = io.BytesIO(data)
        try:
            payload = torch.load(buffer, map_location=self.device, weights_only=True)
        except TypeError:
            buffer.seek(0)
            payload = torch.load(buffer, map_location=self.device)
        self._apply_weights_payload(payload, source="weights bytes", allow_legacy=allow_legacy)

    def _apply_weights_payload(self, payload: Any, *, source: str, allow_legacy: bool = False) -> None:
        from .torch_checkpoint import restore_native_contract

        if not isinstance(payload, dict):
            raise ValueError(f"Invalid torch weights payload from {source}")
        data_state = self._decode_data_state(payload)
        worker_epoch_replay = self._decode_worker_epoch_replay_state(payload)
        rng_state = self._decode_torch_rng_state(payload)
        max_grad_norm = self.components.max_grad_norm
        if "max_grad_norm" in payload:
            max_grad_norm = self._validate_max_grad_norm(payload["max_grad_norm"])
        difficulty_scale = self._difficulty_scale
        if "difficulty_scale" in payload:
            difficulty_scale = normalize_native_control_value("set_data_curriculum", payload["difficulty_scale"])
        hard_sample_weight = self._hard_sample_weight
        if "hard_sample_weight" in payload:
            hard_sample_weight = normalize_native_control_value(
                "set_hard_sample_weight", payload["hard_sample_weight"]
            )
        scheduler_state = payload.get("scheduler")
        if (
            isinstance(self.components.scheduler, torch.optim.lr_scheduler.StepLR)
            and isinstance(scheduler_state, dict)
            and "gamma" in scheduler_state
        ):
            normalize_native_control_value("adjust_scheduler_gamma", scheduler_state["gamma"])
        if max_grad_norm is not None and not self._supports_runtime_grad_clipping():
            raise ValueError("Checkpoint gradient clipping requires single-process, non-sharded Managed Torch")
        model_state = payload.get("model")
        if not isinstance(model_state, dict):
            raise ValueError(f"Torch weights from {source} are missing a model state_dict")
        contract = payload.get("native_contract")
        if contract is None and not allow_legacy:
            raise ValueError("Legacy checkpoint has no native contract; explicitly migrate with allow_legacy=True")
        if contract is not None and restore_native_contract(self, payload):
            self.components.max_grad_norm = max_grad_norm
            self._restore_data_state(data_state)
            self._restore_dataloader_iterator(worker_epoch_replay)
            self._restore_torch_rng_state(rng_state)
            return
        self._load_model_state_dict(model_state)
        optimizer_state = payload.get("optimizer")
        if isinstance(optimizer_state, dict) and not payload.get("optimizer_sharded"):
            self.components.optimizer.load_state_dict(optimizer_state)
        if isinstance(scheduler_state, dict) and self.components.scheduler is not None:
            self.components.scheduler.load_state_dict(scheduler_state)
        adapters = payload.get("active_adapters")
        if isinstance(adapters, dict):
            self._active_adapters = {
                str(name): dict(meta) for name, meta in adapters.items() if isinstance(meta, dict)
            }
        self._difficulty_scale = difficulty_scale
        self._hard_sample_weight = hard_sample_weight
        self.components.max_grad_norm = max_grad_norm
        self._restore_data_state(data_state)
        # Recreate the next worker epoch from its saved loader seed when requested.
        self._restore_dataloader_iterator(worker_epoch_replay)
        # Iterator construction can consume the global generator, so restore RNG last.
        self._restore_torch_rng_state(rng_state)
