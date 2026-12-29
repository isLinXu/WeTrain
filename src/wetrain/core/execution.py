from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class FSDPConfig:
    """Configuration for FullyShardedDataParallel execution."""

    shard_strategy: str = "full"  # "full", "shard_grad_op", "no_shard"
    wrap_min_num_params: int = 0
    use_orig_params: bool = True
    mixed_precision: str | None = None  # "bf16", "fp16", None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_strategy": self.shard_strategy,
            "wrap_min_num_params": self.wrap_min_num_params,
            "use_orig_params": self.use_orig_params,
            "mixed_precision": self.mixed_precision,
        }


@dataclass(slots=True)
class DeepSpeedZeROConfig:
    """Configuration for DeepSpeed ZeRO (Zero Redundancy Optimizer) execution.

    DeepSpeed ZeRO stages:
    - stage 0: Disabled (standard data-parallel).
    - stage 1: Optimizer state partitioning.
    - stage 2: Optimizer state + gradient partitioning.
    - stage 3: Optimizer state + gradient + parameter partitioning.
    """

    stage: int = 2
    allgather_partitions: bool = True
    allgather_bucket_size: int = 2000000000
    overlap_comm: bool = True
    reduce_scatter: bool = True
    reduce_bucket_size: int = 2000000000
    contiguous_gradients: bool = True
    offload_optimizer: bool = False
    offload_param: bool = False
    round_robin_gradients: bool = False
    zero_allow_untested_optimizer: bool = False

    def to_dict(self) -> dict[str, Any]:
        zero_config: dict[str, Any] = {
            "stage": self.stage,
            "allgather_partitions": self.allgather_partitions,
            "allgather_bucket_size": self.allgather_bucket_size,
            "overlap_comm": self.overlap_comm,
            "reduce_scatter": self.reduce_scatter,
            "reduce_bucket_size": self.reduce_bucket_size,
            "contiguous_gradients": self.contiguous_gradients,
        }
        if self.zero_allow_untested_optimizer:
            zero_config["zero_allow_untested_optimizer"] = True
        if self.offload_optimizer:
            zero_config["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
            }
        if self.offload_param:
            zero_config["offload_param"] = {
                "device": "cpu",
                "pin_memory": True,
            }
        if self.round_robin_gradients:
            zero_config["round_robin_gradients"] = True
        return zero_config

    def to_deepspeed_config(
        self,
        *,
        train_batch_size: int | None = None,
        train_micro_batch_size_per_gpu: int | None = None,
        gradient_accumulation_steps: int = 1,
    ) -> dict[str, Any]:
        """Build a full DeepSpeed config dict from this ZeRO config."""
        ds_config: dict[str, Any] = {
            "zero_optimization": self.to_dict(),
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu or 1,
        }
        if train_batch_size is not None:
            ds_config["train_batch_size"] = train_batch_size
        return ds_config


@dataclass(slots=True)
class GradientCheckpointingConfig:
    """Configuration for gradient checkpointing (activation recomputation)."""

    enabled: bool = False
    """Which layers to checkpoint. If None, all eligible layers are checkpointed."""
    checkpoint_layers: set[str] | None = None
    """Use RNG state saving for reproducibility (slower but deterministic)."""
    use_rng: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "checkpoint_layers": sorted(self.checkpoint_layers) if self.checkpoint_layers else None,
            "use_rng": self.use_rng,
        }


@dataclass(slots=True)
class ExecutionConfig:
    backend: str = "torch"
    mode: str = "single"  # "single", "ddp", "fsdp", "deepspeed_zero"
    world_size: int = 1
    rank: int = 0
    init_method: str | None = None
    ddp_backend: str = "gloo"  # "gloo", "nccl"
    sync_metrics: bool = True
    # When True, world_size>1 without init_method raises instead of single-process fallback.
    strict_distributed: bool = False
    fsdp_config: FSDPConfig | None = None
    deepspeed_zero_config: DeepSpeedZeROConfig | None = None
    gradient_checkpointing: GradientCheckpointingConfig | None = None

    def distributed_requested(self) -> bool:
        return self.mode != "single" or self.world_size > 1

    def effective_backend(self) -> str:
        """Return the effective distributed backend name for this config."""
        if self.mode == "fsdp":
            return "nccl" if self._nccl_available() else "gloo"
        if self.mode == "ddp":
            return self.ddp_backend
        if self.mode == "deepspeed_zero":
            return self.ddp_backend
        return self.ddp_backend

    def _nccl_available(self) -> bool:
        try:
            import torch.distributed as dist  # noqa: F811

            return bool(dist.is_nccl_available())
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def validate_device_for_distributed(device: str, mode: str, world_size: int = 1) -> None:
        """Raise if MPS device is combined with an unsupported distributed mode."""
        if str(device).startswith("mps") and (mode != "single" or world_size > 1):
            raise RuntimeError(
                "MPS backend does not support distributed training. Use CPU or CUDA instead."
            )
