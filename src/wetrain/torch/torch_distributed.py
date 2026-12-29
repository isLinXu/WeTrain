"""Distributed transport and distributed training setup for WeTrain.

Provides ``TorchDistributedTransport`` (``DecisionTransport`` backed by
torch.distributed) and ``TorchDistributedMixin`` for distributed initialization,
metric all-reduce, and FSDP wrapping.
"""

from __future__ import annotations

import os
import socket
from os import close
from pathlib import Path
from tempfile import mkstemp
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.execution import ExecutionConfig, FSDPConfig
from .distributed_decision import BroadcastDecision, DecisionTransport


class TorchDistributedTransport:
    """`DecisionTransport` backed by ``torch.distributed.broadcast_object_list``."""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter

    def is_active(self) -> bool:
        return cast(bool, self._adapter._distributed_active())

    def is_primary(self) -> bool:
        return int(self._adapter.execution.rank) == 0

    def broadcast_decisions(
        self, decisions: list[BroadcastDecision] | None
    ) -> list[BroadcastDecision]:
        if not self.is_active():
            return list(decisions or [])
        container: list[Any] = [list(decisions or []) if self.is_primary() else None]
        dist.broadcast_object_list(container, src=0)
        received = container[0]
        return list(received) if received else []

    def barrier(self) -> None:
        self._adapter.synchronize()


# ------------------------------------------------------------------
# Gloo loopback helpers
# ------------------------------------------------------------------


def _default_loopback_interface() -> str | None:
    """Return a local loopback interface name for Gloo when hostname resolution is brittle."""
    try:
        names = {name for _, name in socket.if_nameindex()}
    except OSError:
        return None
    for candidate in ("lo0", "lo"):
        if candidate in names:
            return candidate
    return None


def _ensure_gloo_loopback_interface(backend: str) -> None:
    if backend != "gloo" or os.environ.get("GLOO_SOCKET_IFNAME"):
        return
    interface_name = _default_loopback_interface()
    if interface_name is not None:
        os.environ["GLOO_SOCKET_IFNAME"] = interface_name


# ------------------------------------------------------------------
# Distributed mixin for TorchRuntimeAdapter
# ------------------------------------------------------------------


class TorchDistributedMixin:
    """Mixin for distributed training setup, teardown, and metric synchronization."""

    _dist_init_file: Any = None

    def _distributed_active(self) -> bool:
        return (
            self._distributed_supported
            and self.execution.world_size > 1
            and dist.is_available()
            and dist.is_initialized()
        )

    def metric_sync_active(self) -> bool:
        return self._sync_metrics and self._distributed_active()

    def _all_reduce_mean(self, value: float) -> float:
        """Average a scalar across all ranks so agents observe identical metrics."""
        tensor = torch.tensor([float(value)], dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return float(tensor.item()) / float(self.execution.world_size)

    def synchronize(self) -> None:
        """Barrier across ranks; no-op outside an active process group."""
        if self._distributed_active():
            dist.barrier()

    def coordinate_checkpoint_readiness(self, locally_ready: bool) -> bool:
        """Require every active rank to agree that an async checkpoint is coherent."""
        if not self._distributed_active():
            return locally_ready
        ready = torch.tensor([int(locally_ready)], dtype=torch.int32, device=self.device)
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        return bool(ready.item())

    def decision_transport(self) -> DecisionTransport:
        return TorchDistributedTransport(self)

    def _maybe_enable_distributed(self) -> None:
        if self.execution.mode not in {"ddp", "fsdp", "deepspeed_zero"}:
            return
        ExecutionConfig.validate_device_for_distributed(
            str(self.device),
            self.execution.mode,
            self.execution.world_size,
        )
        if not dist.is_available():
            if self.execution.world_size > 1 or self.execution.mode in {"ddp", "fsdp", "deepspeed_zero"}:
                if bool(getattr(self.execution, "strict_distributed", False)):
                    raise RuntimeError(
                        f"Distributed mode {self.execution.mode!r} was requested but torch.distributed "
                        "is unavailable in this build."
                    )
            self._distributed_supported = False
            return
        if self.execution.world_size > 1 and self.execution.init_method is None:
            if bool(getattr(self.execution, "strict_distributed", False)):
                raise RuntimeError(
                    "Distributed training with world_size>1 requires execution.init_method "
                    "(for example 'env://' or 'file:///path/to/init'). "
                    "Refusing to silently fall back to single-process training."
                )
            # Soft fallback preserves spec-export / readiness reporting: requested
            # but not activated until init_method is provided.
            self._distributed_supported = False
            self._distributed_fallback_reason: str | None = (
                "world_size>1 without init_method; falling back to single-process"
            )
            return
        self._distributed_fallback_reason = None
        if not dist.is_initialized():
            init_method = self.execution.init_method
            if init_method is None:
                fd, path = mkstemp(prefix="wetrain-ddp-", suffix=".init")
                close(fd)
                Path(path).unlink(missing_ok=True)
                Path(path).touch()
                self._dist_init_file = Path(path)
                init_method = f"file://{path}"
            elif init_method == "env://" or (
                isinstance(init_method, str) and init_method.startswith("env://")
            ):
                # Parent processes that only export a spec (or call .torch() before
                # torchrun sets MASTER_*) must not hang or crash here.
                import os

                if not os.environ.get("MASTER_ADDR") or not os.environ.get("MASTER_PORT"):
                    if bool(getattr(self.execution, "strict_distributed", False)):
                        raise RuntimeError(
                            "Distributed init_method='env://' requires MASTER_ADDR and "
                            "MASTER_PORT (as set by torchrun / run_distributed_spec). "
                            "Refusing to silently fall back to single-process training."
                        )
                    self._distributed_supported = False
                    self._distributed_fallback_reason = (
                        "init_method=env:// but MASTER_ADDR/MASTER_PORT unset; "
                        "falling back to single-process"
                    )
                    return
            backend = self.execution.effective_backend()
            _ensure_gloo_loopback_interface(backend)
            dist.init_process_group(
                backend=backend,
                init_method=init_method,
                rank=self.execution.rank,
                world_size=self.execution.world_size,
            )
        if self.execution.mode == "fsdp":
            self._wrap_fsdp()
        elif self.execution.mode == "deepspeed_zero":
            self._wrap_deepspeed_zero()
        else:
            self.components.model = DDP(self.components.model)
        self._distributed_supported = True

    def _wrap_fsdp(self) -> None:
        """Wrap the model with FullyShardedDataParallel."""
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

        fsdp_config = self.execution.fsdp_config or FSDPConfig()

        strategy_map = {
            "full": ShardingStrategy.FULL_SHARD,
            "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
            "no_shard": ShardingStrategy.NO_SHARD,
        }
        strategy = strategy_map.get(fsdp_config.shard_strategy, ShardingStrategy.FULL_SHARD)

        mp_policy = None
        if fsdp_config.mixed_precision == "bf16":
            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
        elif fsdp_config.mixed_precision == "fp16":
            mp_policy = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )

        wrap_kwargs: dict[str, Any] = {
            "sharding_strategy": strategy,
            "use_orig_params": fsdp_config.use_orig_params,
        }
        if mp_policy is not None:
            wrap_kwargs["mixed_precision"] = mp_policy
        if fsdp_config.wrap_min_num_params > 0:
            from functools import partial

            from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
            wrap_kwargs["auto_wrap_policy"] = partial(
                size_based_auto_wrap_policy,
                min_num_params=fsdp_config.wrap_min_num_params,
            )

        self.components.model = FSDP(self.components.model, **wrap_kwargs)

    def shutdown(self) -> None:
        if isinstance(self.components.model, DDP):
            self.components.model = self.components.model.module
        elif self._is_fsdp_model():
            self.components.model = cast(torch.nn.Module, self.components.model.module)
        elif type(self.components.model).__name__ == "DeepSpeedEngine":
            self.components.model = cast(torch.nn.Module, self.components.model.module)
        if self._dist_init_file is not None:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
            self._dist_init_file.unlink(missing_ok=True)
            self._dist_init_file = None
        restore = getattr(self, "_restore_deepspeed_accelerator", None)
        if callable(restore):
            restore()

    def _is_fsdp_model(self) -> bool:
        """Check if the model is wrapped with FSDP without importing FSDP at module level."""
        model = self.components.model
        return type(model).__name__ == "FullyShardedDataParallel"
