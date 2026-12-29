"""Versioned native recovery plans for Managed Torch checkpoints.

No class is imported by a checkpoint-supplied name. Reconstruction uses built-in
mutation targets, the caller's existing class, or an explicitly supplied factory.
Preflight shares existing tensors but never loads into them; only LoRA's small
new parameters are allocated before committing structural replacements.
"""
from __future__ import annotations

from copy import copy, deepcopy
from math import isfinite
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..governance.control_validation import normalize_native_control_value
from ..ops.adapters import LoRALinear
from .torch_mutations import optimizer_constructor_defaults


def type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _adapters(model: nn.Module) -> dict[str, dict[str, Any]]:
    return {name: {"rank": module.rank, "alpha": module.alpha}
            for name, module in model.named_modules() if isinstance(module, LoRALinear)}


def _aliases(model: nn.Module) -> dict[str, str]:
    canonical: dict[int, str] = {}
    return {name: canonical.setdefault(id(parameter), name)
            for name, parameter in model.named_parameters(remove_duplicate=False)}


def _module_types(model: nn.Module) -> dict[str, str]:
    return {name: type_name(module) for name, module in model.named_modules()}


def native_contract(adapter: Any) -> dict[str, Any]:
    model = adapter._mutable_model()
    optimizer = adapter.components.optimizer
    scheduler = adapter.components.scheduler
    result: dict[str, Any] = {
        "schema_version": 1,
        "engine_owned": bool(adapter._is_deepspeed_model() or adapter._is_fsdp_model()),
        "optimizer_type": type_name(optimizer),
        "scheduler_type": type_name(scheduler) if scheduler is not None else None,
        "adapters": _adapters(model),
        "requires_grad": {name: parameter.requires_grad for name, parameter in model.named_parameters()},
    }
    if result["engine_owned"]:
        return result  # Native sharded engines retain their existing recovery path.
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    seen: set[int] = set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group["params"]:
            if id(parameter) not in names or id(parameter) in seen:
                raise ValueError("Checkpoint optimizer parameters must uniquely belong to the model")
            seen.add(id(parameter))
            group_names.append(names[id(parameter)])
        groups.append(group_names)
    result.update(
        optimizer_defaults=deepcopy(optimizer.defaults), parameter_groups=groups,
        scheduler_init=adapter._extract_scheduler_init_kwargs(scheduler),
        module_types=_module_types(model), parameter_aliases=_aliases(model),
    )
    return result


def _skeleton(model: nn.Module, memo: dict[int, nn.Module] | None = None) -> nn.Module:
    memo = {} if memo is None else memo
    if id(model) in memo:
        return memo[id(model)]
    cloned = copy(model)
    memo[id(model)] = cloned
    cloned._modules = {name: _skeleton(child, memo) if child is not None else None
                       for name, child in model._modules.items()}
    return cloned


def _replace(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, leaf, replacement)


def _stage_model(model: nn.Module, desired: dict[str, Any]) -> tuple[nn.Module, dict[str, nn.Module]]:
    staged = _skeleton(model)
    current = _adapters(model)
    replacements: dict[str, nn.Module] = {}
    for path in sorted(set(current) | set(desired), key=lambda name: name.count(".")):
        if current.get(path) == desired.get(path):
            continue
        if not path:
            raise ValueError("Root LoRA topology must be constructed by the caller")
        target = staged.get_submodule(path)
        base = target.base if isinstance(target, LoRALinear) else target
        if not isinstance(base, nn.Linear):
            raise ValueError(f"Cannot reconstruct LoRA on non-Linear module {path}")
        replacement: nn.Module = base
        if path in desired:
            spec = desired[path]
            if not isinstance(spec, dict) or type(spec.get("rank")) is not int or spec["rank"] <= 0:
                raise ValueError("Checkpoint LoRA rank must be a positive integer")
            alpha = float(spec["alpha"])
            if not isfinite(alpha):
                raise ValueError("Checkpoint LoRA alpha must be finite")
            replacement = LoRALinear(base, rank=spec["rank"], alpha=alpha, freeze_base=False, initialize=False)
        replacements[path] = replacement
        _replace(staged, path, replacement)
    return staged, replacements


def _validate_model(staged: nn.Module, contract: dict[str, Any], model_state: dict[str, Any]) -> None:
    if _module_types(staged) != contract.get("module_types"):
        raise ValueError("Checkpoint model module types do not match the supplied architecture")
    if _aliases(staged) != contract.get("parameter_aliases"):
        raise ValueError("Checkpoint parameter aliases do not match the supplied architecture")
    parameters = dict(staged.named_parameters())
    flags = contract.get("requires_grad")
    if not isinstance(flags, dict) or flags.keys() != parameters.keys() or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Checkpoint requires_grad mapping is incompatible")
    expected = staged.state_dict()
    if expected.keys() != model_state.keys():
        raise ValueError("Checkpoint model state keys are incompatible")
    for name, tensor in expected.items():
        saved = model_state[name]
        if isinstance(tensor, torch.Tensor):
            if not isinstance(saved, torch.Tensor) or saved.shape != tensor.shape or saved.dtype != tensor.dtype:
                raise ValueError(f"Checkpoint model tensor shape/dtype mismatch: {name}")


def _optimizer_groups(staged: nn.Module, contract: dict[str, Any], state: dict[str, Any]) -> list[dict[str, Any]]:
    names = contract.get("parameter_groups")
    saved = state.get("param_groups")
    if not isinstance(names, list) or not isinstance(saved, list) or len(names) != len(saved) or not names:
        raise ValueError("Checkpoint optimizer parameter groups are incompatible")
    parameters = dict(staged.named_parameters())
    used_names: set[str] = set()
    used_ids: set[int] = set()
    groups = []
    for group_names, saved_group in zip(names, saved, strict=True):
        if not isinstance(group_names, list) or not isinstance(saved_group, dict):
            raise ValueError("Invalid checkpoint parameter groups")
        ids = saved_group.get("params")
        if not isinstance(ids, list) or len(ids) != len(group_names):
            raise ValueError("Checkpoint parameter groups have different lengths")
        for name, param_id in zip(group_names, ids, strict=True):
            if not isinstance(name, str) or name not in parameters or name in used_names:
                raise ValueError("Checkpoint parameter groups contain missing or duplicate names")
            if type(param_id) is not int or param_id in used_ids:
                raise ValueError("Checkpoint parameter groups contain duplicate or invalid state IDs")
            used_names.add(name)
            used_ids.add(param_id)
        groups.append({"params": [parameters[name] for name in group_names]})
    return groups


def _validate_optimizer(optimizer: Optimizer) -> None:
    # The native loader validates group counts but not Adam/momentum buffer shape.
    if type(optimizer) not in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW):
        return
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if not state:
                continue
            required = set()
            if type(optimizer) in (torch.optim.Adam, torch.optim.AdamW):
                required = {"step", "exp_avg", "exp_avg_sq"}
                if group.get("amsgrad"):
                    required.add("max_exp_avg_sq")
            if not required.issubset(state):
                raise ValueError("Checkpoint optimizer state is missing required buffers")
            if "step" in required:
                step = state["step"]
                if not isinstance(step, torch.Tensor) or step.numel() != 1 or not bool(torch.isfinite(step).all()):
                    raise ValueError("Checkpoint optimizer step must be a finite scalar tensor")
            for name in ("momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in state and (not isinstance(state[name], torch.Tensor) or state[name].shape != parameter.shape):
                    raise ValueError(f"Checkpoint optimizer buffer shape mismatch: {name}")


def restore_native_contract(adapter: Any, payload: dict[str, Any]) -> bool:
    """Stage all known structural checks, then publish into the existing model.

    Returns False for an explicitly engine-owned, compatible sidecar. Arbitrary
    custom load hooks can still fail during commit; the Runtime latches those
    failures rather than treating them as atomic rollbacks.
    """
    contract = payload.get("native_contract")
    if not isinstance(contract, dict) or type(contract.get("schema_version")) is not int or contract["schema_version"] != 1:
        raise ValueError("Unsupported native checkpoint schema")
    model = adapter._mutable_model()
    engine_owned = bool(adapter._is_deepspeed_model() or adapter._is_fsdp_model())
    if contract.get("engine_owned") is not engine_owned:
        raise ValueError("Checkpoint engine ownership does not match the runtime")
    if engine_owned:
        if contract != native_contract(adapter):
            raise ValueError("Native engine checkpoint structure must match the caller's configured engine")
        return False
    desired = contract.get("adapters")
    if not isinstance(desired, dict):
        raise ValueError("Checkpoint adapter topology must be a mapping")
    if payload.get("active_adapters") != desired:
        raise ValueError("Checkpoint adapter metadata disagrees with native structure")
    if adapter._distributed_active() or getattr(adapter, "_compile_enabled", False):
        flags = {name: p.requires_grad for name, p in model.named_parameters()}
        if desired != _adapters(model) or contract.get("requires_grad") != flags:
            raise ValueError("Structural recovery requires an unwrapped, uncompiled model")
    staged, replacements = _stage_model(model, desired)
    _validate_model(staged, contract, payload["model"])
    optimizer_state = payload.get("optimizer")
    if not isinstance(optimizer_state, dict) or payload.get("optimizer_sharded"):
        raise ValueError("Managed checkpoint requires complete optimizer state")
    groups = _optimizer_groups(staged, contract, optimizer_state)
    expected_parameters = [tuple(group["params"]) for group in groups]
    defaults = contract.get("optimizer_defaults")
    if not isinstance(defaults, dict):
        raise ValueError("Checkpoint optimizer defaults must be a mapping")
    factories = adapter.components.checkpoint_factories or {}
    optimizer_type = contract.get("optimizer_type")
    known: dict[str, Any] = {f"{cls.__module__}.{cls.__qualname__}": cls
                             for cls in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW)}
    current_optimizer = adapter.components.optimizer
    known[type_name(current_optimizer)] = type(current_optimizer)
    if optimizer_type in factories:
        optimizer = factories[optimizer_type](groups, deepcopy(defaults))
    elif optimizer_type in known:
        optimizer_class = known[optimizer_type]
        optimizer = optimizer_class(groups, **optimizer_constructor_defaults(optimizer_class, deepcopy(defaults)))
    else:
        raise ValueError("Unknown optimizer type; supply an explicit checkpoint factory")
    if not isinstance(optimizer, Optimizer) or type_name(optimizer) != optimizer_type:
        raise ValueError("Checkpoint optimizer factory returned an incompatible type")
    if len(optimizer.param_groups) != len(expected_parameters):
        raise ValueError("Checkpoint optimizer factory changed parameter groups")
    for group, expected in zip(optimizer.param_groups, expected_parameters, strict=True):
        actual = group["params"]
        if len(actual) != len(expected) or any(a is not b for a, b in zip(actual, expected, strict=True)):
            raise ValueError("Checkpoint optimizer factory changed parameter bindings")
    if type(optimizer) in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW):
        for saved_group in optimizer_state["param_groups"]:
            if not optimizer.defaults.keys() <= saved_group.keys():
                raise ValueError("Checkpoint optimizer parameter groups are missing native options")
    scheduler = None
    scheduler_type = contract.get("scheduler_type")
    scheduler_state = payload.get("scheduler")
    scheduler_init = contract.get("scheduler_init")
    if not isinstance(scheduler_init, dict):
        raise ValueError("Checkpoint scheduler config must be a mapping")
    scheduler_init = dict(scheduler_init)
    if scheduler_type is not None:
        if not isinstance(scheduler_state, dict):
            raise ValueError("Checkpoint scheduler state is missing")
        step_lr_type = (
            f"{torch.optim.lr_scheduler.StepLR.__module__}."
            f"{torch.optim.lr_scheduler.StepLR.__qualname__}"
        )
        if scheduler_type == step_lr_type:
            scheduler_init["gamma"] = normalize_native_control_value(
                "adjust_scheduler_gamma", scheduler_init.get("gamma")
            )
            scheduler_state = dict(scheduler_state)
            if "gamma" in scheduler_state:
                scheduler_state["gamma"] = normalize_native_control_value(
                    "adjust_scheduler_gamma", scheduler_state["gamma"]
                )
        schedulers: dict[str, Any] = {f"{cls.__module__}.{cls.__qualname__}": cls for cls in (
            torch.optim.lr_scheduler.StepLR, torch.optim.lr_scheduler.CosineAnnealingLR,
        )}
        if scheduler_type in factories:
            scheduler = factories[scheduler_type](optimizer, deepcopy(scheduler_init), deepcopy(scheduler_state))
        elif scheduler_type in schedulers:
            scheduler = schedulers[scheduler_type](optimizer, **scheduler_init)
        else:
            raise ValueError("Unknown scheduler type; supply an explicit checkpoint factory")
        if type_name(scheduler) != scheduler_type or scheduler.optimizer is not optimizer:
            raise ValueError("Checkpoint scheduler factory returned an incompatible binding")
    elif scheduler_state is not None:
        raise ValueError("Checkpoint contains scheduler state without a scheduler contract")
    # Construct schedulers first: their initialization can change optimizer LRs.
    optimizer.load_state_dict(optimizer_state)
    _validate_optimizer(optimizer)
    if scheduler is not None:
        scheduler.load_state_dict(deepcopy(scheduler_state))
    difficulty = normalize_native_control_value(
        "set_data_curriculum", payload.get("difficulty_scale", 1.0)
    )
    hardness = normalize_native_control_value(
        "set_hard_sample_weight", payload.get("hard_sample_weight", 1.0)
    )
    for path, replacement in replacements.items():
        _replace(model, path, replacement)
    adapter._load_model_state_dict(payload["model"])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(contract["requires_grad"][name])
        parameter.grad = None
    adapter.components.optimizer = optimizer
    adapter.components.scheduler = scheduler
    adapter._optimizer_class = type(optimizer)
    adapter._optimizer_defaults = dict(optimizer.defaults)
    adapter._scheduler_class = type(scheduler) if scheduler is not None else None
    adapter._scheduler_defaults = dict(scheduler_init)
    adapter._active_adapters = deepcopy(desired)
    adapter._difficulty_scale = difficulty
    adapter._hard_sample_weight = hardness
    return True
