from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict
from inspect import signature
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..core.execution import ExecutionConfig
from ..core.runtime_types import RuntimeResult
from ..torch.torch_agent_spec import TorchAgentCodecRegistry, build_agent_from_spec
from ..torch.torch_backend import TorchComponents, TorchExperiment
from ..torch.torch_dataset_codec import (
    TorchDatasetCodecRegistry,
    dataset_codec_config,
    dataset_length,
    qualified_dataset_type,
)
from ..torch.torch_loss_codec import (
    TorchLossCodecRegistry,
    loss_codec_config,
    qualified_loss_type,
    validate_rebuilt_loss,
)
from ..torch.torch_model_codec import (
    TorchModelCodecRegistry,
    model_codec_config,
    qualified_model_type,
)
from ..torch.torch_optimizer_codec import (
    TorchOptimizerCodecRegistry,
    optimizer_codec_config,
    optimizer_parameter_groups,
    qualified_optimizer_type,
)
from ..torch.torch_scheduler_codec import (
    TorchSchedulerCodecRegistry,
    qualified_scheduler_type,
    scheduler_codec_config,
)
from .specs import TorchDatasetSpec, TorchExecutionSpec, TorchModelSpec, TorchOptimizerSpec

MODULE_BUILDERS: dict[str, Any] = {
    "Linear": nn.Linear,
    "ReLU": nn.ReLU,
    "Tanh": nn.Tanh,
    "Sigmoid": nn.Sigmoid,
    "LeakyReLU": nn.LeakyReLU,
    "GELU": nn.GELU,
    "ELU": nn.ELU,
    "SiLU": nn.SiLU,
    "Hardtanh": nn.Hardtanh,
    "Identity": nn.Identity,
    "Dropout": nn.Dropout,
    "Embedding": nn.Embedding,
    "Flatten": nn.Flatten,
    "LayerNorm": nn.LayerNorm,
    "Conv1d": nn.Conv1d,
    "Conv2d": nn.Conv2d,
    "Conv3d": nn.Conv3d,
    "BatchNorm1d": nn.BatchNorm1d,
    "BatchNorm2d": nn.BatchNorm2d,
    "MaxPool1d": nn.MaxPool1d,
    "MaxPool2d": nn.MaxPool2d,
    "AvgPool2d": nn.AvgPool2d,
    "AdaptiveAvgPool2d": nn.AdaptiveAvgPool2d,
}

# ``Sequential`` is handled structurally in ``_module_from_model_spec`` rather
# than via a builder, but it is part of the supported module surface.
SEQUENTIAL_MODULE_TYPE = "Sequential"

OPTIMIZER_BUILDERS: dict[str, Any] = {
    "SGD": SGD,
    "Adam": Adam,
    "AdamW": AdamW,
}

SCHEDULER_BUILDERS: dict[str, Any] = {
    "StepLR": StepLR,
    "CosineAnnealingLR": CosineAnnealingLR,
    "ReduceLROnPlateau": ReduceLROnPlateau,
}

LOSS_BUILDERS: dict[str, Any] = {
    "MSELoss": nn.MSELoss,
    "L1Loss": nn.L1Loss,
    "SmoothL1Loss": nn.SmoothL1Loss,
    "HuberLoss": nn.HuberLoss,
    "BCEWithLogitsLoss": nn.BCEWithLogitsLoss,
    "BCELoss": nn.BCELoss,
    "CrossEntropyLoss": nn.CrossEntropyLoss,
    "NLLLoss": nn.NLLLoss,
    "KLDivLoss": nn.KLDivLoss,
}

DATASET_BUILDERS: dict[str, Any] = {
    "TensorDataset": TensorDataset,
}

# Pluggable builder registry for user-defined module types.
_CUSTOM_MODULE_BUILDERS: dict[str, Any] = {}


def register_module_builder(name: str, builder: Any) -> None:
    """Register a custom module builder for Spec-driven model construction.

    Example::

        from transformers import BertModel
        register_module_builder("BertModel", BertModel)

    This registry remains process-local for compatibility. Spawn-based
    distributed specs should use ``TorchModelCodecRegistry`` so the required
    builder and exact custom module identity cross the worker boundary.
    """
    _CUSTOM_MODULE_BUILDERS[name] = builder


def supported_torch_subset() -> dict[str, list[str]]:
    """Single source of truth for the spec export/rebuild operator surface.

    The README "Supported PyTorch Subset" table is generated from (and checked
    against) this mapping so documentation cannot silently drift from the actual
    builder registries in this module.
    """
    return {
        "Modules": list(MODULE_BUILDERS) + [SEQUENTIAL_MODULE_TYPE],
        "Optimizers": list(OPTIMIZER_BUILDERS),
        "Schedulers": list(SCHEDULER_BUILDERS),
        "Loss functions": list(LOSS_BUILDERS),
        "Dataset export": list(DATASET_BUILDERS),
    }


def _dtype_from_name(name: str) -> torch.dtype:
    dtype_name = name.removeprefix("torch.")
    return getattr(torch, dtype_name, torch.float32)


def _tensor_from_serialized(value: Any) -> torch.Tensor:
    if isinstance(value, dict) and "values" in value:
        tensor = torch.tensor(value["values"], dtype=_dtype_from_name(str(value.get("dtype", "float32"))))
        return tensor.reshape(value["shape"]) if "shape" in value else tensor
    return torch.tensor(value, dtype=torch.float32)


def _value_from_serialized(value: Any) -> Any:
    if isinstance(value, dict):
        value_type = value.get("__type__")
        if value_type == "tensor":
            return _tensor_from_serialized(value)
        if value_type == "float":
            tokens = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}
            token = value.get("value")
            if token not in tokens:
                raise ValueError("Invalid serialized non-finite float")
            return tokens[token]
        if value_type == "tuple":
            return tuple(_value_from_serialized(item) for item in value.get("items", []))
        if value_type == "dict":
            return {
                _value_from_serialized(key): _value_from_serialized(item)
                for key, item in value.get("items", [])
            }
        if "values" in value and "dtype" in value:
            return _tensor_from_serialized(value)
        return {key: _value_from_serialized(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_value_from_serialized(item) for item in value]
    return value


def _module_from_model_spec(
    model_spec: TorchModelSpec,
    *,
    model_codecs: TorchModelCodecRegistry | None = None,
) -> nn.Module:
    if model_spec.codec_id is not None:
        if model_spec.children:
            raise ValueError("Custom Torch model codec specs must own the complete module tree")
        if model_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom model codec {model_spec.codec_id!r}; "
                "pass model_codecs explicitly to the runner."
            )
        codec = model_codecs.get(model_spec.codec_id)
        if model_spec.module_type != qualified_model_type(codec.model_type):
            raise ValueError(
                f"Torch model codec {codec.codec_id!r} is registered for "
                f"{qualified_model_type(codec.model_type)}, not {model_spec.module_type!r}"
            )
        try:
            model = codec.build(deepcopy(model_spec.init_kwargs))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Torch model codec {codec.codec_id!r} failed to build a model: {exc}") from exc
        if type(model) is not codec.model_type:
            raise TypeError(
                f"Torch model codec {codec.codec_id!r} must build exactly {qualified_model_type(codec.model_type)}"
            )
        if model_codec_config(codec, model) != model_spec.init_kwargs:
            raise ValueError(f"Torch model codec {codec.codec_id!r} did not preserve its encoded configuration")
        return model

    if model_spec.module_type == "Sequential":
        return nn.Sequential(
            *[_module_from_model_spec(child, model_codecs=model_codecs) for child in model_spec.children]
        )
    builder = MODULE_BUILDERS.get(model_spec.module_type)
    if builder is None:
        builder = _CUSTOM_MODULE_BUILDERS.get(model_spec.module_type)
    if builder is None and "." in model_spec.module_type:
        builder = _CUSTOM_MODULE_BUILDERS.get(model_spec.module_type.rsplit(".", 1)[-1])
    if builder is None:
        raise ValueError(f"Unsupported model type in execution spec: {model_spec.module_type}")
    return cast(nn.Module, builder(**model_spec.init_kwargs))


def _load_model_state(model: nn.Module, model_spec: TorchModelSpec) -> nn.Module:
    if model_spec.state_dict:
        state_dict = {
            name: _tensor_from_serialized(value)
            for name, value in model_spec.state_dict.items()
        }
        # Loading normally casts into the destination dtype. Restore the types
        # first, per tensor (including integer buffers and mixed-dtype modules),
        # without replacing Parameter objects or breaking shared parameters.
        targets = model.state_dict(keep_vars=True)
        for name, tensor in state_dict.items():
            serialized = model_spec.state_dict[name]
            target = targets.get(name)
            if isinstance(serialized, dict) and "dtype" in serialized and isinstance(target, torch.Tensor):
                target.data = target.data.to(dtype=tensor.dtype)
        model.load_state_dict(state_dict)
    return model


def build_model_from_spec(
    spec: TorchExecutionSpec,
    *,
    model_codecs: TorchModelCodecRegistry | None = None,
) -> nn.Module:
    model = _module_from_model_spec(spec.model, model_codecs=model_codecs)
    return _load_model_state(model, spec.model)


def build_optimizer_from_spec(
    spec: TorchExecutionSpec,
    model: nn.Module,
    *,
    optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
    overrides: dict[str, Any] | None = None,
) -> Optimizer:
    optimizer_spec = spec.optimizer
    if optimizer_spec.codec_id is None:
        return build_optimizer_from_parameters(optimizer_spec, model.parameters(), overrides=overrides)
    if optimizer_codecs is None:
        raise ValueError(
            f"Torch execution spec requires custom optimizer codec {optimizer_spec.codec_id!r}; "
            "pass optimizer_codecs explicitly to the runner."
        )

    codec = optimizer_codecs.get(optimizer_spec.codec_id)
    expected_type = qualified_optimizer_type(codec.optimizer_type)
    if optimizer_spec.optimizer_type != expected_type:
        raise ValueError(
            f"Torch optimizer codec {codec.codec_id!r} is registered for {expected_type}, "
            f"not {optimizer_spec.optimizer_type!r}"
        )
    named_parameters = dict(model.named_parameters())
    missing_names = sorted(
        {name for group in optimizer_spec.parameter_groups for name in group} - set(named_parameters)
    )
    if missing_names:
        raise ValueError(f"Torch optimizer spec references model parameters that do not exist: {missing_names}")
    parameter_groups = [
        [named_parameters[name] for name in group]
        for group in optimizer_spec.parameter_groups
    ]
    try:
        optimizer = codec.build(parameter_groups, deepcopy(optimizer_spec.codec_config))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch optimizer codec {codec.codec_id!r} failed to build an optimizer: {exc}") from exc
    if type(optimizer) is not codec.optimizer_type:
        raise TypeError(f"Torch optimizer codec {codec.codec_id!r} must build exactly {expected_type}")
    if optimizer_parameter_groups(optimizer, model) != optimizer_spec.parameter_groups:
        raise ValueError(f"Torch optimizer codec {codec.codec_id!r} did not preserve its parameter groups")
    if optimizer_codec_config(codec, optimizer) != optimizer_spec.codec_config:
        raise ValueError(f"Torch optimizer codec {codec.codec_id!r} did not preserve its encoded configuration")

    if optimizer_spec.state_dict:
        serialized_state = _value_from_serialized(optimizer_spec.state_dict)
        if not isinstance(serialized_state, dict):
            raise TypeError("Custom Torch optimizer state_dict must decode to a mapping")
        state_groups = serialized_state.get("param_groups")
        if not isinstance(state_groups, list) or len(state_groups) != len(optimizer_spec.parameter_groups):
            raise ValueError("Custom Torch optimizer state_dict parameter groups do not match the spec")
        for state_group, names in zip(state_groups, optimizer_spec.parameter_groups, strict=True):
            state_parameters = state_group.get("params") if isinstance(state_group, dict) else None
            if not isinstance(state_parameters, list) or len(state_parameters) != len(names):
                raise ValueError("Custom Torch optimizer state_dict parameter layout does not match the spec")
        optimizer.load_state_dict(serialized_state)
    for group in optimizer.param_groups:
        for key, value in (overrides or {}).items():
            if key in group:
                group[key] = value
    return optimizer


def build_optimizer_from_parameters(
    optimizer_spec: TorchOptimizerSpec,
    parameters: Iterable[nn.Parameter],
    *,
    overrides: dict[str, Any] | None = None,
) -> Optimizer:
    """Build an optimizer from a spec, with explicit per-run overrides."""
    if optimizer_spec.codec_id is not None:
        raise ValueError(
            "Custom Torch optimizer codecs require model parameter names and groups; "
            "use build_optimizer_from_spec() with the rebuilt model."
        )
    builder = OPTIMIZER_BUILDERS.get(optimizer_spec.optimizer_type)
    if builder is None:
        raise ValueError(f"Unsupported optimizer type in execution spec: {optimizer_spec.optimizer_type}")
    init_kwargs = {**optimizer_spec.init_kwargs, **(overrides or {})}
    optimizer = builder(parameters, **init_kwargs)
    if optimizer_spec.state_dict:
        optimizer.load_state_dict(_value_from_serialized(optimizer_spec.state_dict))
        for param_group in optimizer.param_groups:
            for key, value in init_kwargs.items():
                if key in param_group:
                    param_group[key] = value
    return cast(Optimizer, optimizer)


def build_loss_from_spec(
    spec: TorchExecutionSpec,
    *,
    loss_codecs: TorchLossCodecRegistry | None = None,
) -> nn.Module:
    if spec.loss.codec_id is not None:
        if loss_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom loss codec {spec.loss.codec_id!r}; "
                "pass loss_codecs explicitly to the runner."
            )
        codec = loss_codecs.get(spec.loss.codec_id)
        if spec.loss.loss_type != qualified_loss_type(codec.loss_type):
            raise ValueError(
                f"Torch loss codec {codec.codec_id!r} is registered for "
                f"{qualified_loss_type(codec.loss_type)}, not {spec.loss.loss_type!r}"
            )
        try:
            loss_fn = codec.build(deepcopy(spec.loss.init_kwargs))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Torch loss codec {codec.codec_id!r} failed to build a loss: {exc}") from exc
        validate_rebuilt_loss(loss_fn, codec)
        if loss_codec_config(codec, loss_fn) != spec.loss.init_kwargs:
            raise ValueError(f"Torch loss codec {codec.codec_id!r} did not preserve its encoded configuration")
    else:
        builder = LOSS_BUILDERS.get(spec.loss.loss_type)
        if builder is None:
            raise ValueError(f"Unsupported loss type in execution spec: {spec.loss.loss_type}")
        init_kwargs = {
            key: _value_from_serialized(value)
            for key, value in spec.loss.init_kwargs.items()
        }
        loss_fn = cast(nn.Module, builder(**init_kwargs))

    if spec.loss.state_dict:
        state_dict = {
            name: _value_from_serialized(value)
            for name, value in spec.loss.state_dict.items()
        }
        targets = loss_fn.state_dict(keep_vars=True)
        for name, tensor in state_dict.items():
            serialized = spec.loss.state_dict[name]
            target = targets.get(name)
            if isinstance(serialized, dict) and "dtype" in serialized and isinstance(target, torch.Tensor):
                target.data = target.data.to(dtype=tensor.dtype)
        loss_fn.load_state_dict(state_dict)
    return loss_fn


def build_scheduler_from_spec(
    spec: TorchExecutionSpec,
    optimizer: Optimizer,
    *,
    scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
) -> LRScheduler | None:
    scheduler_spec = spec.scheduler
    if scheduler_spec is None:
        return None
    if scheduler_spec.codec_id is not None:
        if scheduler_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom scheduler codec {scheduler_spec.codec_id!r}; "
                "pass scheduler_codecs explicitly to the runner."
            )
        codec = scheduler_codecs.get(scheduler_spec.codec_id)
        expected_type = qualified_scheduler_type(codec.scheduler_type)
        if scheduler_spec.scheduler_type != expected_type:
            raise ValueError(
                f"Torch scheduler codec {codec.codec_id!r} is registered for {expected_type}, "
                f"not {scheduler_spec.scheduler_type!r}"
            )
        try:
            scheduler = codec.build(optimizer, deepcopy(scheduler_spec.codec_config))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Torch scheduler codec {codec.codec_id!r} failed to build a scheduler: {exc}") from exc
        if type(scheduler) is not codec.scheduler_type:
            raise TypeError(f"Torch scheduler codec {codec.codec_id!r} must build exactly {expected_type}")
        if scheduler.optimizer is not optimizer:
            raise ValueError(f"Torch scheduler codec {codec.codec_id!r} must bind to the supplied optimizer")
        if scheduler_codec_config(codec, scheduler) != scheduler_spec.codec_config:
            raise ValueError(f"Torch scheduler codec {codec.codec_id!r} did not preserve its encoded configuration")
    else:
        builder = SCHEDULER_BUILDERS.get(scheduler_spec.scheduler_type)
        if builder is None:
            raise ValueError(f"Unsupported scheduler type in execution spec: {scheduler_spec.scheduler_type}")
        scheduler = cast(LRScheduler, builder(optimizer, **scheduler_spec.init_kwargs))
    if scheduler_spec.state_dict:
        state_dict = _value_from_serialized(scheduler_spec.state_dict)
        if not isinstance(state_dict, dict):
            raise TypeError("Torch scheduler state_dict must decode to a mapping")
        scheduler.load_state_dict(state_dict)
        if scheduler.optimizer is not optimizer:
            raise ValueError("Torch scheduler state_dict changed its optimizer binding")
        if scheduler_spec.codec_id is None:
            for key, value in scheduler_spec.init_kwargs.items():
                if hasattr(scheduler, key):
                    setattr(scheduler, key, value)
        elif scheduler_codecs is not None:
            codec = scheduler_codecs.get(scheduler_spec.codec_id)
            if scheduler_codec_config(codec, scheduler) != scheduler_spec.codec_config:
                raise ValueError(
                    f"Torch scheduler codec {codec.codec_id!r} state did not preserve its encoded configuration"
                )
    return scheduler


def build_dataset_from_spec(
    dataset_spec: TorchDatasetSpec,
    *,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> Dataset[Any]:
    if dataset_spec.codec_id is not None:
        if dataset_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom dataset codec {dataset_spec.codec_id!r}; "
                "pass dataset_codecs explicitly to the runner."
            )
        codec = dataset_codecs.get(dataset_spec.codec_id)
        if dataset_spec.dataset_type != qualified_dataset_type(codec.dataset_type):
            raise ValueError(
                f"Torch dataset codec {codec.codec_id!r} is registered for "
                f"{qualified_dataset_type(codec.dataset_type)}, not {dataset_spec.dataset_type!r}"
            )
        try:
            dataset = codec.build(deepcopy(dataset_spec.codec_config))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Torch dataset codec {codec.codec_id!r} failed to build a dataset: {exc}") from exc
        if type(dataset) is not codec.dataset_type:
            raise TypeError(
                f"Torch dataset codec {codec.codec_id!r} must build exactly "
                f"{qualified_dataset_type(codec.dataset_type)}"
            )
        if dataset_codec_config(codec, dataset) != dataset_spec.codec_config:
            raise ValueError(f"Torch dataset codec {codec.codec_id!r} did not preserve its encoded configuration")
    else:
        builder = DATASET_BUILDERS.get(dataset_spec.dataset_type)
        if builder is None:
            raise ValueError(f"Unsupported dataset type in execution spec: {dataset_spec.dataset_type}")
        if set(dataset_spec.tensors) != {"inputs", "targets"}:
            raise ValueError("TensorDataset specs must include exactly 'inputs' and 'targets' tensors")
        inputs = _tensor_from_serialized(dataset_spec.tensors["inputs"])
        targets = _tensor_from_serialized(dataset_spec.tensors["targets"])
        dataset = cast(Any, builder)(inputs, targets)

    actual_length = dataset_length(dataset)
    if dataset_spec.length is not None and actual_length != dataset_spec.length:
        raise ValueError(
            f"Torch dataset codec produced {actual_length} samples, but the spec expects {dataset_spec.length}"
        )
    return dataset


def build_dataloader_from_spec(
    spec: TorchExecutionSpec,
    *,
    execution: ExecutionConfig | None = None,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> DataLoader[Any]:
    dataset = build_dataset_from_spec(spec.dataset, dataset_codecs=dataset_codecs)
    active_execution = execution or spec.execution
    supported_parameters = signature(DataLoader).parameters
    loader_options: dict[str, Any] = {
        "num_workers": spec.dataset.num_workers,
        "pin_memory": spec.dataset.pin_memory,
        "timeout": spec.dataset.timeout,
        "persistent_workers": spec.dataset.persistent_workers,
        "prefetch_factor": spec.dataset.prefetch_factor,
        "pin_memory_device": spec.dataset.pin_memory_device,
        "in_order": spec.dataset.in_order,
    }
    defaults: dict[str, Any] = {
        "num_workers": 0,
        "pin_memory": False,
        "timeout": 0.0,
        "persistent_workers": False,
        "prefetch_factor": None,
        "pin_memory_device": "",
        "in_order": True,
    }
    unsupported = [
        name
        for name, value in loader_options.items()
        if name not in supported_parameters and value != defaults[name]
    ]
    if unsupported:
        raise ValueError(
            "The installed PyTorch DataLoader does not support spec options: "
            f"{sorted(unsupported)}"
        )
    loader_options = {name: value for name, value in loader_options.items() if name in supported_parameters}
    loader = DataLoader(
        dataset,
        batch_size=spec.dataset.batch_size,
        shuffle=spec.dataset.shuffle,
        drop_last=spec.dataset.drop_last,
        **loader_options,
    )
    from ..torch.torch_utils import maybe_wrap_distributed_dataloader

    return cast(
        DataLoader[Any],
        maybe_wrap_distributed_dataloader(
            loader,
            active_execution,
            enabled=active_execution.world_size > 1
            and active_execution.mode in {"ddp", "fsdp", "deepspeed_zero"},
        ),
    )


def build_components_from_spec(
    spec: TorchExecutionSpec,
    *,
    execution: ExecutionConfig | None = None,
    model_codecs: TorchModelCodecRegistry | None = None,
    optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
    scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
    loss_codecs: TorchLossCodecRegistry | None = None,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> TorchComponents:
    active_execution = execution or spec.execution
    model = build_model_from_spec(spec, model_codecs=model_codecs)
    optimizer = build_optimizer_from_spec(spec, model, optimizer_codecs=optimizer_codecs)
    scheduler = build_scheduler_from_spec(spec, optimizer, scheduler_codecs=scheduler_codecs)
    loss_fn = build_loss_from_spec(spec, loss_codecs=loss_codecs)
    dataloader = build_dataloader_from_spec(
        spec,
        execution=active_execution,
        dataset_codecs=dataset_codecs,
    )
    runtime = dict(spec.runtime)
    return TorchComponents(
        model=model,
        optimizer=optimizer,
        dataloader=dataloader,
        loss_fn=loss_fn,
        scheduler=scheduler,
        device=str(runtime.get("device", "cpu")),
        use_amp=bool(runtime.get("use_amp", False)),
        use_compile=bool(runtime.get("use_compile", False)),
        compile_backend=runtime.get("compile_backend"),
        execution=active_execution,
        max_grad_norm=runtime.get("max_grad_norm"),
    )


def experiment_from_spec(
    spec: TorchExecutionSpec,
    *,
    execution: ExecutionConfig | None = None,
    rank_suffix: str | None = None,
    agent_codecs: TorchAgentCodecRegistry | None = None,
    model_codecs: TorchModelCodecRegistry | None = None,
    optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
    scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
    loss_codecs: TorchLossCodecRegistry | None = None,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> TorchExperiment:
    components = build_components_from_spec(
        spec,
        execution=execution,
        model_codecs=model_codecs,
        optimizer_codecs=optimizer_codecs,
        scheduler_codecs=scheduler_codecs,
        loss_codecs=loss_codecs,
        dataset_codecs=dataset_codecs,
    )
    experiment_name = spec.experiment_name
    if rank_suffix:
        experiment_name = f"{experiment_name}-{rank_suffix}"
    exp = cast(TorchExperiment, TorchExperiment(experiment_name).artifacts(Path(spec.artifacts.root)))
    exp.enable_checkpoints = spec.artifacts.enable_checkpoints
    exp.enable_memory = spec.artifacts.enable_memory
    exp.torch(
        model=components.model,
        optimizer=components.optimizer,
        dataloader=components.dataloader,
        loss_fn=components.loss_fn,
        scheduler=components.scheduler,
        device=components.device,
        use_amp=components.use_amp,
        use_compile=components.use_compile,
        compile_backend=components.compile_backend,
        execution=components.execution,
        max_grad_norm=components.max_grad_norm,
    )
    exp.goal(**asdict(spec.goal))
    for agent_spec in spec.agents:
        agent = build_agent_from_spec(agent_spec, agent_codecs=agent_codecs)
        exp.agent(agent)
        if agent_spec.policy_adapter is not None:
            exp.graph.mutate_node(agent.name, adapt_policy=True)
    if spec.intervention_policy is not None:
        exp.interventions(spec.intervention_policy)
    if spec.rollback_policy is not None:
        exp.rollback(**spec.rollback_policy.to_dict())
    if spec.dataset.config:
        exp.graph.mutate_node("torch_dataset", **spec.dataset.config)
    if (
        components.execution is not None
        and components.execution.mode in {"ddp", "fsdp", "deepspeed_zero"}
        and components.execution.world_size > 1
    ):
        exp.graph.mutate_node(
            "torch_dataset",
            distributed_sampler=True,
            sampler_rank=components.execution.rank,
            sampler_world_size=components.execution.world_size,
        )
    return exp


def run_spec(
    spec: TorchExecutionSpec,
    *,
    execution: ExecutionConfig | None = None,
    rank_suffix: str | None = None,
    agent_codecs: TorchAgentCodecRegistry | None = None,
    model_codecs: TorchModelCodecRegistry | None = None,
    optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
    scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
    loss_codecs: TorchLossCodecRegistry | None = None,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> RuntimeResult:
    exp = experiment_from_spec(
        spec,
        execution=execution,
        rank_suffix=rank_suffix,
        agent_codecs=agent_codecs,
        model_codecs=model_codecs,
        optimizer_codecs=optimizer_codecs,
        scheduler_codecs=scheduler_codecs,
        loss_codecs=loss_codecs,
        dataset_codecs=dataset_codecs,
    )
    return cast(RuntimeResult, exp.run())
