"""Multi-GPU DDP/FSDP support for WeTrain.

Provides:
- MultiGPUConfig: configuration for multi-GPU DDP training.
- FSDPSetupConfig: configuration for FSDP setup.
- setup_ddp: initializes DDP on multi-GPU.
- setup_fsdp: initializes FSDP on multi-GPU.
- cleanup_ddp: cleans up DDP/FSDP resources.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


@dataclass
class MultiGPUConfig:
    """Configuration for multi-GPU DDP training.

    Extends ExecutionConfig with additional multi-GPU settings:
    - GPU affinity (which GPUs to use)
    - NCCL socket configuration
    - Gradient bucket sizes
    """

    world_size: int = 1
    rank: int = 0
    backend: str = "nccl"  # "nccl", "gloo"
    init_method: str | None = None
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    gpu_ids: list[int] | None = None
    gradient_bucket_cap_mb: int = 25

    @property
    def effective_backend(self) -> str:
        """Return the effective backend name, falling back to gloo if NCCL unavailable."""
        if self.backend == "nccl":
            return "nccl" if dist.is_nccl_available() else "gloo"
        return self.backend

    @property
    def local_rank(self) -> int:
        """Return the local rank (GPU index on this node)."""
        if self.gpu_ids is not None and self.rank < len(self.gpu_ids):
            return self.gpu_ids[self.rank]
        return self.rank

    def to_env_dict(self) -> dict[str, str]:
        """Export as environment variable dict for subprocess spawning."""
        return {
            "WORLD_SIZE": str(self.world_size),
            "RANK": str(self.rank),
            "LOCAL_RANK": str(self.local_rank),
            "MASTER_ADDR": self.master_addr,
            "MASTER_PORT": str(self.master_port),
        }


@dataclass
class FSDPSetupConfig:
    """Configuration for FSDP setup with convenience helpers."""

    world_size: int = 1
    rank: int = 0
    backend: str = "nccl"
    init_method: str | None = None
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    shard_strategy: str = "full"  # "full", "shard_grad_op", "no_shard"
    mixed_precision: str | None = None  # "bf16", "fp16", None
    use_orig_params: bool = True
    wrap_min_num_params: int = 0
    cpu_offload: bool = False

    @property
    def local_rank(self) -> int:
        return self.rank

    def to_env_dict(self) -> dict[str, str]:
        return {
            "WORLD_SIZE": str(self.world_size),
            "RANK": str(self.rank),
            "LOCAL_RANK": str(self.local_rank),
            "MASTER_ADDR": self.master_addr,
            "MASTER_PORT": str(self.master_port),
        }


def setup_ddp(config: MultiGPUConfig | None = None) -> MultiGPUConfig:
    """Initialize DDP on multi-GPU.

    Args:
        config: DDP configuration. If None, reads from environment variables
                (WORLD_SIZE, RANK, MASTER_ADDR, MASTER_PORT).

    Returns:
        The effective MultiGPUConfig used for initialization.
    """
    if config is None:
        config = MultiGPUConfig(
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
            rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29500")),
        )

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available on this system.")

    if dist.is_initialized():
        return config

    backend = config.effective_backend
    init_method = config.init_method or f"tcp://{config.master_addr}:{config.master_port}"

    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=config.rank,
        world_size=config.world_size,
    )

    # Set device affinity
    if torch.cuda.is_available():
        local_rank = config.local_rank
        torch.cuda.set_device(local_rank)

    return config


def setup_fsdp(
    model: torch.nn.Module,
    config: FSDPSetupConfig | None = None,
) -> tuple[torch.nn.Module, FSDPSetupConfig]:
    """Initialize FSDP on multi-GPU and wrap the model.

    Args:
        model: The PyTorch model to wrap with FSDP.
        config: FSDP configuration. If None, reads from environment variables.

    Returns:
        A tuple of (wrapped_model, effective_config).
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

    if config is None:
        config = FSDPSetupConfig(
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
            rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29500")),
        )

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available on this system.")

    if not dist.is_initialized():
        backend = "nccl" if dist.is_nccl_available() else "gloo"
        init_method = config.init_method or f"tcp://{config.master_addr}:{config.master_port}"
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=config.rank,
            world_size=config.world_size,
        )

    # Set device affinity
    if torch.cuda.is_available():
        torch.cuda.set_device(config.local_rank)

    strategy_map = {
        "full": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    strategy = strategy_map.get(config.shard_strategy, ShardingStrategy.FULL_SHARD)

    mp_policy = None
    if config.mixed_precision == "bf16":
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    elif config.mixed_precision == "fp16":
        mp_policy = MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )

    wrap_kwargs: dict[str, Any] = {
        "sharding_strategy": strategy,
        "use_orig_params": config.use_orig_params,
    }
    if mp_policy is not None:
        wrap_kwargs["mixed_precision"] = mp_policy

    if config.wrap_min_num_params > 0:
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
        wrap_kwargs["auto_wrap_policy"] = size_based_auto_wrap_policy
        wrap_kwargs["min_num_params"] = config.wrap_min_num_params

    if config.cpu_offload:
        from torch.distributed.fsdp import CPUOffload
        wrap_kwargs["cpu_offload"] = CPUOffload(offload_params=True)

    wrapped_model = FSDP(model, **wrap_kwargs)
    return wrapped_model, config


def cleanup_ddp() -> None:
    """Clean up DDP/FSDP resources.

    Destroys the process group if initialized.
    """
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
