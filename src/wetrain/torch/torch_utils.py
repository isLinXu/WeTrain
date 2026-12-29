"""Low-level PyTorch utility functions for WeTrain's torch backend."""

from __future__ import annotations

from collections.abc import Iterable
from inspect import signature
from math import hypot, isfinite, isnan
from typing import Any, cast

import torch
from torch.optim import Optimizer

from .loss_strategy import CallableLossStrategy, LossStrategy

SampleWeightFn = Any  # Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _coerce_loss_strategy(loss_strategy: Any | None) -> LossStrategy | None:
    if loss_strategy is None:
        return None
    if hasattr(loss_strategy, "per_sample_loss"):
        return cast(LossStrategy, loss_strategy)
    if callable(loss_strategy):
        return CallableLossStrategy(loss_strategy)
    raise TypeError(
        "loss_strategy must implement `per_sample_loss(loss_fn, predictions, targets)` or be callable."
    )


def _export_optimizer_kwargs(optimizer: Optimizer) -> dict[str, Any]:
    accepted_kwargs = set(signature(optimizer.__class__.__init__).parameters)
    init_kwargs = {
        key: value
        for key, value in optimizer.defaults.items()
        if key in accepted_kwargs and isinstance(value, (bool, int, float, str, tuple))
    }
    init_kwargs["lr"] = optimizer.param_groups[0]["lr"]
    return init_kwargs


def _serialize_torch_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "__type__": "tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
    if isinstance(value, float) and not isfinite(value):
        token = "nan" if isnan(value) else "inf" if value > 0 else "-inf"
        return {"__type__": "float", "value": token}
    if isinstance(value, tuple):
        return {
            "__type__": "tuple",
            "items": [_serialize_torch_value(item) for item in value],
        }
    if isinstance(value, list):
        return [_serialize_torch_value(item) for item in value]
    if isinstance(value, dict):
        return {
            "__type__": "dict",
            "items": [
                [_serialize_torch_value(key), _serialize_torch_value(item)]
                for key, item in value.items()
            ],
        }
    return value


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        return type(batch)(_move_batch_to_device(item, device) for item in batch)
    if isinstance(batch, dict):
        return {key: _move_batch_to_device(value, device) for key, value in batch.items()}
    return batch


def _batch_size(batch: Any) -> int:
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0])
    if isinstance(batch, (list, tuple)) and batch:
        return _batch_size(batch[0])
    if isinstance(batch, dict) and batch:
        return _batch_size(next(iter(batch.values())))
    return 1


def _tensor_l2_norm(tensor: torch.Tensor) -> float:
    """Stable local norm without squaring in the source dtype or densifying.

    Scale real components before accumulation, including before sparse duplicate
    summation. Restoring scale in Python avoids overflowing a float32 result when
    the true norm is representable as a Python float. Original tensors are read-only.
    """
    detached = tensor.detach()
    sparse = detached.layout != torch.strided
    coo = detached.to_sparse(layout=torch.sparse_coo) if sparse else None
    values = coo._values() if coo is not None else detached
    components = torch.view_as_real(values.resolve_conj()) if values.is_complex() else values
    if not components.is_floating_point():
        components = components.double()
    elif components.dtype not in (torch.float32, torch.float64):
        components = components.float()
    if components.numel() == 0:
        return 0.0
    scale = float(components.abs().amax().item())
    if not isfinite(scale) or scale == 0.0:
        return scale
    normalized = components / scale
    if coo is not None:
        scaled_values = torch.view_as_complex(normalized.contiguous()) if values.is_complex() else normalized
        # Reconstruct as uncoalesced: conversions from compressed layouts can
        # claim coalescence while retaining repeated column indices.
        merged = torch.sparse_coo_tensor(
            coo._indices(), scaled_values, size=coo.shape, device=values.device,
        ).coalesce().values()
        normalized = torch.view_as_real(merged) if merged.is_complex() else merged
    return scale * float(torch.linalg.vector_norm(normalized).item())


def _tensor_norm_sum(tensors: Iterable[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        norm = _tensor_l2_norm(tensor)
        if isnan(norm):
            return norm  # hypot(inf, nan) otherwise masks a real NaN.
        total = hypot(total, norm)
    return total


def _gradient_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    return _tensor_norm_sum(parameter.grad for parameter in parameters if parameter.grad is not None)


def _clip_gradient_norm(
    parameters: Iterable[torch.nn.Parameter], max_norm: float, *, total_norm: float | None = None
) -> float:
    """Scale dense or sparse gradients to a global L2 norm threshold in place."""
    if not isfinite(max_norm) or max_norm < 0:
        raise ValueError("max_norm must be a finite non-negative number")
    parameters = [parameter for parameter in parameters if parameter.grad is not None]
    norm = _gradient_norm(parameters) if total_norm is None else float(total_norm)
    coefficient = max_norm / (norm + 1e-6)
    if not isnan(coefficient):
        coefficient = min(1.0, coefficient)
    with torch.no_grad():
        for parameter in parameters:
            gradient = parameter.grad
            assert gradient is not None
            if gradient.layout == torch.strided:
                gradient.mul_(coefficient)
            elif gradient.layout == torch.sparse_coo:
                gradient._values().mul_(coefficient)
            elif gradient.layout in {
                torch.sparse_csr,
                torch.sparse_csc,
                torch.sparse_bsr,
                torch.sparse_bsc,
            }:
                gradient.values().mul_(coefficient)
            else:
                raise ValueError(f"Unsupported gradient layout for clipping: {gradient.layout}")
    return norm


def _parameter_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    return _tensor_norm_sum(parameters)


def _activation_mean(tensor: torch.Tensor) -> float:
    return float(tensor.detach().abs().mean().item())


def maybe_wrap_distributed_dataloader(
    dataloader: Any,
    execution: Any,
    *,
    enabled: bool = True,
) -> Any:
    """Attach a ``DistributedSampler`` when distributed training is active.

    Leaves custom user samplers alone. Rebuilds the DataLoader with
    ``shuffle=False`` when wrapping a default sequential/random sampler.
    """
    if not enabled or dataloader is None or execution is None:
        return dataloader
    world_size = int(getattr(execution, "world_size", 1) or 1)
    mode = str(getattr(execution, "mode", "single") or "single")
    if world_size <= 1 or mode not in {"ddp", "fsdp", "deepspeed_zero"}:
        return dataloader

    from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
    from torch.utils.data.distributed import DistributedSampler

    existing = getattr(dataloader, "sampler", None)
    if isinstance(existing, DistributedSampler):
        return dataloader
    if existing is not None and not isinstance(existing, (RandomSampler, SequentialSampler)):
        # Honour explicit custom samplers (WeightedRandomSampler, etc.).
        return dataloader

    shuffle = isinstance(existing, RandomSampler) or bool(getattr(dataloader, "shuffle", False))
    rank = int(getattr(execution, "rank", 0) or 0)
    sampler: DistributedSampler[Any] = DistributedSampler(
        dataloader.dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
    )
    kwargs: dict[str, Any] = {
        "batch_size": dataloader.batch_size,
        "num_workers": dataloader.num_workers,
        "collate_fn": dataloader.collate_fn,
        "pin_memory": dataloader.pin_memory,
        "drop_last": dataloader.drop_last,
        "timeout": dataloader.timeout,
        "worker_init_fn": dataloader.worker_init_fn,
        "multiprocessing_context": dataloader.multiprocessing_context,
        "generator": dataloader.generator,
        "persistent_workers": bool(getattr(dataloader, "persistent_workers", False)),
    }
    prefetch_factor = getattr(dataloader, "prefetch_factor", None)
    if prefetch_factor is not None:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataloader.dataset, sampler=sampler, shuffle=False, **kwargs)
