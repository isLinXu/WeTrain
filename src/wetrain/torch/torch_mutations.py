"""Model mutation utilities for TorchRuntimeAdapter.

Provides freeze/unfreeze, LoRA injection/removal, optimizer switching,
scheduler gamma adjustment, gradient checkpointing, and model compilation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import nn
from torch.optim import SGD, Adam, AdamW

from ..governance.control_validation import normalize_native_control_value
from ..ops.adapters import AdapterSpec, LoRALinear


def optimizer_constructor_defaults(optimizer_class: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    """Adapt AdamW's internal Adam flag without discarding unknown options."""
    kwargs = dict(defaults)
    if optimizer_class is AdamW and "decoupled_weight_decay" in kwargs:
        # Torch 2.10 records this inherited flag, but AdamW's constructor does
        # not accept it. AdamW always enables decoupled weight decay itself.
        if kwargs.pop("decoupled_weight_decay") is not True:
            raise ValueError("AdamW requires decoupled_weight_decay=True")
    return kwargs


class TorchMutationMixin:
    """Mixin for model and optimizer mutations."""

    def freeze_modules(self, module_names: list[str]) -> list[str]:
        changed: list[str] = []
        for module_name, module in self._mutable_model().named_modules():
            if module_name not in module_names:
                continue
            for parameter_name, parameter in module.named_parameters(recurse=False):
                if parameter.requires_grad:
                    parameter.requires_grad = False
                    changed.append(f"{module_name}.{parameter_name}" if module_name else parameter_name)
        if changed:
            self.rebuild_optimizer()
        return changed

    def unfreeze_modules(self, module_names: list[str]) -> list[str]:
        changed: list[str] = []
        for module_name, module in self._mutable_model().named_modules():
            if module_name not in module_names:
                continue
            for parameter_name, parameter in module.named_parameters(recurse=False):
                if not parameter.requires_grad:
                    parameter.requires_grad = True
                    changed.append(f"{module_name}.{parameter_name}" if module_name else parameter_name)
        if changed:
            self.rebuild_optimizer()
        return changed

    def rebuild_optimizer(self) -> None:
        trainable_parameters = [parameter for parameter in self._mutable_model().parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise ValueError("Cannot rebuild optimizer with zero trainable parameters.")
        kwargs = optimizer_constructor_defaults(self._optimizer_class, self._optimizer_defaults)
        self.components.optimizer = self._optimizer_class(trainable_parameters, **kwargs)
        self._rebuild_scheduler()

    def switch_optimizer(
        self,
        optimizer_name: str,
        *,
        learning_rate: float | None = None,
        **optimizer_kwargs: Any,
    ) -> str:
        if self._is_deepspeed_model():
            raise RuntimeError(
                "switch_optimizer is not supported when DeepSpeed ZeRO is active. "
                "Use deepspeed_zero_config to set the optimizer instead."
            )
        optimizer_classes = {
            "sgd": SGD,
            "adam": Adam,
            "adamw": AdamW,
        }
        normalized = optimizer_name.lower()
        optimizer_class = optimizer_classes.get(normalized)
        if optimizer_class is None:
            supported = ", ".join(sorted(optimizer_classes))
            raise ValueError(f"Unsupported optimizer switch target: {optimizer_name}. Supported: {supported}.")

        trainable_parameters = [parameter for parameter in self._mutable_model().parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise ValueError("Cannot switch optimizer with zero trainable parameters.")
        kwargs = dict(optimizer_kwargs)
        if learning_rate is None:
            learning_rate = float(self.components.optimizer.param_groups[0]["lr"])
        kwargs["lr"] = learning_rate
        self.components.optimizer = optimizer_class(trainable_parameters, **kwargs)
        self._optimizer_class = optimizer_class
        self._optimizer_defaults = dict(self.components.optimizer.defaults)
        self._rebuild_scheduler()
        return normalized

    def scheduler_name(self) -> str:
        if self.components.scheduler is None:
            return ""
        return cast(str, self.components.scheduler.__class__.__name__)

    def scheduler_last_lr(self) -> float:
        if self.components.scheduler is None or not hasattr(self.components.scheduler, "get_last_lr"):
            return float(self.components.optimizer.param_groups[0]["lr"])
        return float(self.components.scheduler.get_last_lr()[0])

    def _extract_scheduler_init_kwargs(self, scheduler: Any | None) -> dict[str, Any]:
        if scheduler is None:
            return {}
        if isinstance(scheduler, torch.optim.lr_scheduler.StepLR):
            return {
                "step_size": scheduler.step_size,
                "gamma": scheduler.gamma,
            }
        if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            return {
                "T_max": scheduler.T_max,
                "eta_min": scheduler.eta_min,
            }
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            return {
                "mode": scheduler.mode,
                "factor": scheduler.factor,
                "patience": scheduler.patience,
                "threshold": scheduler.threshold,
                "threshold_mode": scheduler.threshold_mode,
                "cooldown": scheduler.cooldown,
                "min_lr": list(scheduler.min_lrs),
                "eps": scheduler.eps,
            }
        return {}

    def _rebuild_scheduler(self) -> None:
        if self._scheduler_class is None:
            return
        self.components.scheduler = self._scheduler_class(self.components.optimizer, **self._scheduler_defaults)

    def set_scheduler_gamma(self, gamma: float) -> float:
        gamma = normalize_native_control_value("adjust_scheduler_gamma", gamma)
        if self.components.scheduler is None or not isinstance(
            self.components.scheduler,
            torch.optim.lr_scheduler.StepLR,
        ):
            raise ValueError("Active runtime backend does not support StepLR gamma mutation.")
        self.components.scheduler.gamma = gamma
        self._scheduler_defaults["gamma"] = gamma
        return gamma

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self._mutable_model().parameters() if parameter.requires_grad)

    def frozen_parameter_names(self) -> list[str]:
        frozen: list[str] = []
        for name, parameter in self._mutable_model().named_parameters():
            if not parameter.requires_grad:
                frozen.append(name)
        return frozen

    def adapter_parameter_count(self) -> int:
        total = 0
        for module in self._mutable_model().modules():
            if isinstance(module, LoRALinear):
                total += module.lora_a.numel() + module.lora_b.numel()
        return total

    def inject_lora(self, spec: AdapterSpec) -> list[str]:
        changed: list[str] = []
        for module_name in spec.module_names:
            parent, leaf_name = self._resolve_parent(module_name)
            target = getattr(parent, leaf_name)
            if isinstance(target, LoRALinear):
                continue
            if not isinstance(target, nn.Linear):
                continue
            wrapped = LoRALinear(target, rank=spec.rank, alpha=spec.alpha)
            setattr(parent, leaf_name, wrapped.to(self.device))
            self._active_adapters[module_name] = {"rank": spec.rank, "alpha": spec.alpha}
            changed.append(module_name)
        if changed:
            self.rebuild_optimizer()
        return changed

    def remove_lora(self, module_names: list[str]) -> list[str]:
        changed: list[str] = []
        for module_name in module_names:
            parent, leaf_name = self._resolve_parent(module_name)
            target = getattr(parent, leaf_name)
            if not isinstance(target, LoRALinear):
                continue
            target.base.weight.requires_grad = True
            if target.base.bias is not None:
                target.base.bias.requires_grad = True
            setattr(parent, leaf_name, target.base.to(self.device))
            self._active_adapters.pop(module_name, None)
            changed.append(module_name)
        if changed:
            self.rebuild_optimizer()
        return changed

    def active_adapters(self) -> dict[str, dict[str, float | int]]:
        return dict(self._active_adapters)

    def set_difficulty_scale(self, difficulty_scale: float) -> float:
        difficulty_scale = normalize_native_control_value("set_data_curriculum", difficulty_scale)
        self._difficulty_scale = difficulty_scale
        return self._difficulty_scale

    def set_hard_sample_weight(self, weight: float) -> float:
        weight = normalize_native_control_value("set_hard_sample_weight", weight)
        self._hard_sample_weight = weight
        return self._hard_sample_weight

    def set_max_grad_norm(self, value: float) -> float:
        """Configure native gradient clipping for the next Managed Torch step."""
        if not self._supports_runtime_grad_clipping():
            raise ValueError("Gradient clipping currently requires single-process, non-sharded Managed Torch")
        normalized = self._validate_max_grad_norm(value)
        if normalized is None:
            raise ValueError("max_grad_norm must be a finite non-negative number")
        applied = float(normalized)
        self.components.max_grad_norm = applied
        return applied

    def runtime_capabilities(self) -> dict[str, Any]:
        cuda_memory_allocated_mb = 0.0
        cuda_memory_reserved_mb = 0.0
        if self.device.type == "cuda" and torch.cuda.is_available():
            cuda_memory_allocated_mb = torch.cuda.memory_allocated(self.device) / (1024 * 1024)
            cuda_memory_reserved_mb = torch.cuda.memory_reserved(self.device) / (1024 * 1024)
        return {
            "amp_enabled": self._amp_enabled,
            "amp_requested": self._amp_requested,
            "compile_enabled": self._compile_enabled,
            "compile_requested": self._compile_requested,
            "compile_backend": self._compile_backend or "",
            "gc_enabled": self._gc_enabled,
            "execution_mode": self.execution.mode,
            "execution_backend": self.execution.backend,
            "distributed_requested": self.execution.distributed_requested(),
            "distributed_supported": self._distributed_supported,
            "distributed_metric_sync": self.metric_sync_active(),
            "world_size": self.execution.world_size,
            "rank": self.execution.rank,
            "cuda_memory_allocated_mb": cuda_memory_allocated_mb,
            "cuda_memory_reserved_mb": cuda_memory_reserved_mb,
        }

    def _resolve_parent(self, module_name: str) -> tuple[nn.Module, str]:
        parts = module_name.split(".")
        parent = self._mutable_model()
        for part in parts[:-1]:
            parent = getattr(parent, part)
        return parent, parts[-1]

    def _maybe_compile_model(self) -> None:
        if not self.components.use_compile:
            return
        if not hasattr(torch, "compile"):
            return
        try:
            if self._compile_backend:
                self.components.model = torch.compile(self.components.model, backend=self._compile_backend)
            else:
                self.components.model = torch.compile(self.components.model)
            self._compile_enabled = True
        except Exception:  # noqa: BLE001
            self._compile_enabled = False

    def enable_gradient_checkpointing(self) -> bool:
        """Enable gradient checkpointing on the model.

        Returns True if checkpointing was successfully enabled, False otherwise.
        """
        gc_config = self.components.execution.gradient_checkpointing if self.components.execution else None
        if gc_config is None or not gc_config.enabled:
            return False
        try:
            eligible = self._eligible_checkpoint_modules(
                self._mutable_model(),
                gc_config.checkpoint_layers,
            )
            if not eligible:
                return False

            preserve_rng_state = gc_config.use_rng
            for module in eligible:
                mod_any: Any = module
                if hasattr(mod_any, "gradient_checkpointing_enable"):
                    mod_any.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": preserve_rng_state}
                    )
                else:
                    original_forward = mod_any.forward
                    mod_any._wetrain_gc_original_forward = original_forward
                    mod_any.forward = self._make_gc_forward(module, preserve_rng_state)
            self._gc_enabled = True
            return True
        except Exception:  # noqa: BLE001
            return False

    def _maybe_enable_gradient_checkpointing(self) -> None:
        """Try to enable gradient checkpointing during initialization."""
        self.enable_gradient_checkpointing()

    @staticmethod
    def _make_gc_forward(module: nn.Module, preserve_rng_state: bool) -> Any:
        """Create a gradient-checkpointing forward for a module."""
        from torch.utils.checkpoint import checkpoint as torch_checkpoint

        original_forward = cast(Callable[..., Any], module._wetrain_gc_original_forward)

        def gc_forward(*args: Any, **kwargs: Any) -> Any:
            return torch_checkpoint(
                original_forward,
                *args,
                use_reentrant=False,
                preserve_rng_state=preserve_rng_state,
                **kwargs,
            )

        return gc_forward

    @staticmethod
    def _is_stateful_module(module: nn.Module) -> bool:
        """Check if a module has state that would be lost by gradient checkpointing."""
        stateful_types = (
            nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.SyncBatchNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
            nn.LayerNorm, nn.GroupNorm,
        )
        if isinstance(module, stateful_types):
            return True
        if hasattr(module, "auxiliary_losses") and callable(module.auxiliary_losses):
            return True
        return False

    @staticmethod
    def _eligible_checkpoint_modules(
        model: nn.Module,
        checkpoint_layers: set[str] | None = None,
    ) -> list[nn.Module]:
        """Return modules eligible for gradient checkpointing (non-stateful)."""
        eligible: list[nn.Module] = []
        for name, module in model.named_modules():
            if TorchMutationMixin._is_stateful_module(module):
                continue
            if checkpoint_layers is not None and name not in checkpoint_layers:
                continue
            if name == "":
                continue
            if isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
                continue
            eligible.append(module)
        return eligible
