"""Zero-boilerplate automatic framework detection & control-plane attachment.

Instead of remembering 14+ factory functions (``build_verl_adapter``,
``build_trl_callback``, ``build_mlx_lm_adapter``, ``build_deepspeed_adapter``,
...), callers can invoke :func:`auto_attach` with either:

- An explicit ``framework="..."`` name, or
- A live framework object (HuggingFace/TRL/Axolotl ``Trainer``,
  ``DeepSpeedEngine``, TorchTitan ``OptimizersContainer``, Apple ``mlx``
  optimizer, or any PyTorch-like optimizer) for automatic duck-typed dispatch.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitGate
from wetrain.integrations.accelerate import build_accelerate_adapter
from wetrain.integrations.areal import build_areal_adapter
from wetrain.integrations.axolotl import build_axolotl_callback
from wetrain.integrations.deepspeed import build_deepspeed_adapter
from wetrain.integrations.diffusers import build_diffusers_adapter
from wetrain.integrations.foreign import ForeignTrainerAdapter
from wetrain.integrations.lerobot import build_lerobot_adapter
from wetrain.integrations.megatron import build_megatron_adapter
from wetrain.integrations.mlx_lm import build_mlx_lm_adapter
from wetrain.integrations.openrlhf import build_openrlhf_adapter
from wetrain.integrations.pytrio import build_pytrio_adapter
from wetrain.integrations.ray_train import build_ray_train_adapter
from wetrain.integrations.slime import build_slime_adapter
from wetrain.integrations.torchtitan import build_torchtitan_adapter
from wetrain.integrations.torchtune import build_torchtune_adapter
from wetrain.integrations.trl import build_trl_callback
from wetrain.integrations.tunix import build_tunix_adapter
from wetrain.integrations.twinkle import build_twinkle_adapter
from wetrain.integrations.verl import build_verl_adapter

SUPPORTED_FRAMEWORKS: tuple[str, ...] = (
    "pytrio",
    "verl",
    "trl",
    "openrlhf",
    "torchtune",
    "megatron",
    "torchtitan",
    "deepspeed",
    "mlx_lm",
    "diffusers",
    "lerobot",
    "areal",
    "axolotl",
    "accelerate",
    "ray_train",
    "slime",
    "tunix",
    "twinkle",
    "foreign",
)


def detect_framework(target: Any) -> str:
    """Infer the best matching WeTrain adapter framework key from a live object."""
    if target is None:
        return "foreign"

    cls_name = type(target).__name__.lower()
    mod_name = str(getattr(type(target), "__module__", "")).lower()

    if (
        "twinkle" in cls_name
        or "twinkle" in mod_name
        or (hasattr(target, "forward_backward") and hasattr(target, "optim_step") and hasattr(target, "save_state"))
    ):
        return "twinkle"

    if "accelerate" in mod_name or (hasattr(target, "prepare") and hasattr(target, "backward")):
        return "accelerate"

    if "ray" in mod_name and "train" in mod_name:
        return "ray_train"

    if "deepspeed" in cls_name or "deepspeed" in mod_name or (
        hasattr(target, "optimizer") and hasattr(target, "allreduce_gradients")
    ):
        return "deepspeed"

    if hasattr(target, "optimizers") and isinstance(target.optimizers, list):
        return "torchtitan"

    if "axolotl" in cls_name or "axolotl" in mod_name:
        return "axolotl"

    if hasattr(target, "add_callback") and callable(target.add_callback):
        return "trl"

    if ("mlx" in mod_name or hasattr(target, "learning_rate")) and not hasattr(target, "param_groups"):
        return "mlx_lm"

    if "megatron" in cls_name or "megatron" in mod_name:
        return "megatron"

    if "diffusers" in mod_name:
        return "diffusers"

    if "lerobot" in mod_name:
        return "lerobot"

    if "areal" in mod_name:
        return "areal"

    if "verl" in mod_name:
        return "verl"

    if "openrlhf" in mod_name:
        return "openrlhf"

    if "torchtune" in mod_name:
        return "torchtune"

    return "foreign"


def auto_attach(
    bridge: GenericTrainingBridge,
    *,
    target: Any = None,
    framework: str | None = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
    collapse_monitor: CollapseSpectralMonitor | None = None,
    learning_rate: float | None = None,
    lr_getter: Callable[[], float] | None = None,
    lr_setter: Callable[[float], None] | None = None,
) -> Any:
    """Auto-detect framework (or honor explicit ``framework``) and attach a thin adapter.

    If ``target`` is a HuggingFace / TRL / Axolotl Trainer with ``add_callback``,
    the constructed callback is automatically registered on ``target`` and returned.
    """
    resolved = (framework or detect_framework(target)).strip().lower()

    if resolved == "deepspeed":
        is_engine = target is not None and hasattr(target, "optimizer") and not hasattr(target, "param_groups")
        return build_deepspeed_adapter(
            bridge,
            engine=target if is_engine else None,
            optimizer=None if is_engine else target,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
        )

    if resolved == "torchtitan":
        is_container = target is not None and hasattr(target, "optimizers")
        return build_torchtitan_adapter(
            bridge,
            optimizers_container=target if is_container else None,
            optimizer=None if is_container else target,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
        )

    if resolved == "mlx_lm":
        return build_mlx_lm_adapter(
            bridge,
            optimizer=target,
            learning_rate=learning_rate,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            collapse_monitor=collapse_monitor,
        )

    if resolved in {"trl", "axolotl"}:
        builder = build_axolotl_callback if resolved == "axolotl" else build_trl_callback
        is_trainer = target is not None and hasattr(target, "add_callback") and callable(target.add_callback)
        opt = getattr(target, "optimizer", None) if is_trainer else target
        cb = builder(
            bridge,
            optimizer=opt,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
        )
        if is_trainer:
            target.add_callback(cb)
        return cb

    if resolved == "pytrio":
        return build_pytrio_adapter(
            bridge,
            learning_rate=learning_rate or 5e-5,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
        )

    if resolved == "twinkle":
        is_opt = target is not None and hasattr(target, "param_groups")
        return build_twinkle_adapter(
            bridge,
            learning_rate=learning_rate or 1e-4,
            optimizer=target if is_opt else None,
            lr_getter=lr_getter,
            lr_setter=lr_setter,
            apply_learning_rate=apply_learning_rate,
            pre_commit_gate=pre_commit_gate,
            collapse_monitor=collapse_monitor,
        )

    rl_builders: dict[str, Callable[..., Any]] = {
        "verl": build_verl_adapter,
        "openrlhf": build_openrlhf_adapter,
        "torchtune": build_torchtune_adapter,
        "megatron": build_megatron_adapter,
        "diffusers": build_diffusers_adapter,
        "lerobot": build_lerobot_adapter,
        "areal": build_areal_adapter,
        "accelerate": build_accelerate_adapter,
        "ray_train": build_ray_train_adapter,
        "slime": build_slime_adapter,
        "tunix": build_tunix_adapter,
    }
    if resolved in rl_builders:
        builder = rl_builders[resolved]
        accepted = inspect.signature(builder).parameters
        candidate_kwargs: dict[str, Any] = {
            "optimizer": target,
            "learning_rate": learning_rate,
            "lr_getter": lr_getter,
            "lr_setter": lr_setter,
            "apply_learning_rate": apply_learning_rate,
            "pre_commit_gate": pre_commit_gate,
            "collapse_monitor": collapse_monitor,
        }
        filtered = {k: v for k, v in candidate_kwargs.items() if k in accepted}
        return builder(bridge, **filtered)

    if resolved == "foreign":
        return ForeignTrainerAdapter(
            bridge,
            optimizer=target if hasattr(target, "param_groups") else None,
            apply_learning_rate=apply_learning_rate,
        )

    raise ValueError(
        f"Unsupported framework {resolved!r}. Supported: {', '.join(SUPPORTED_FRAMEWORKS)}"
    )


__all__ = [
    "SUPPORTED_FRAMEWORKS",
    "auto_attach",
    "detect_framework",
]
