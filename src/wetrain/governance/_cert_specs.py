"""Declarative certification specifications for WeTrain foreign control-plane adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True, slots=True)
class AdapterCertSpec:
    """Declarative specification for certifying a foreign control-plane adapter."""

    name: str
    builder_name: str
    l1_metrics: Mapping[str, float]
    l2_metrics: Mapping[str, float]
    l3_metrics: Mapping[str, float]
    step_method: str | None = None
    step_arg: str = "step"
    hf_callback: bool = False
    guard_metric: str = "kl"
    guard_threshold: float = 0.10
    goal_metric: str = "reward"
    goal_direction: str = "max"
    goal_target: float = 1.0

    def invoke_step(self, adapter: Any, metrics: Mapping[str, float], step: int) -> Any:
        payload = dict(metrics)
        if self.hf_callback:
            state = SimpleNamespace(global_step=step)
            control = SimpleNamespace(should_training_stop=False)
            return adapter.on_log(None, state, control, logs=payload)
        if self.step_method is None:
            raise ValueError(f"AdapterCertSpec '{self.name}' must define step_method or hf_callback=True")
        fn = getattr(adapter, self.step_method)
        return fn(payload, **{self.step_arg: step})


_GRAD_NORM_SPEC_DEFAULTS: dict[str, Any] = {
    "guard_metric": "grad_norm",
    "guard_threshold": 5.0,
    "goal_metric": "loss",
    "goal_direction": "min",
    "goal_target": 0.0,
}

ADAPTER_CERT_SPECS: tuple[AdapterCertSpec, ...] = (
    AdapterCertSpec(
        name="verl",
        builder_name="build_verl_adapter",
        step_method="report_verl_step",
        l1_metrics={"actor/pg_loss": 0.4, "actor/kl_loss": 0.02, "critic/score/mean": 0.5},
        l2_metrics={"actor/pg_loss": 0.4, "actor/kl_loss": 0.35, "critic/score/mean": 0.5},
        l3_metrics={"actor/pg_loss": 0.9, "actor/kl_loss": 12.0, "critic/score/mean": 0.2},
    ),
    AdapterCertSpec(
        name="trl",
        builder_name="build_trl_callback",
        hf_callback=True,
        l1_metrics={"loss": 0.5, "kl": 0.02, "reward": 0.5},
        l2_metrics={"loss": 0.5, "kl": 0.35, "reward": 0.5},
        l3_metrics={"loss": 0.9, "kl": 12.0, "reward": 0.2},
    ),
    AdapterCertSpec(
        name="openrlhf",
        builder_name="build_openrlhf_adapter",
        step_method="report_openrlhf_step",
        l1_metrics={"policy_loss": 0.4, "kl_mean": 0.02, "return": 0.5},
        l2_metrics={"policy_loss": 0.4, "kl_mean": 0.35, "return": 0.5},
        l3_metrics={"policy_loss": 0.9, "kl_mean": 12.0, "return": 0.2},
    ),
    AdapterCertSpec(
        name="torchtune",
        builder_name="build_torchtune_adapter",
        step_method="report_recipe_step",
        l1_metrics={"loss": 0.5, "kl_loss": 0.02, "reward": 0.5},
        l2_metrics={"loss": 0.5, "kl_loss": 0.35, "reward": 0.5},
        l3_metrics={"loss": 0.9, "kl_loss": 12.0, "reward": 0.2},
    ),
    AdapterCertSpec(
        name="megatron",
        builder_name="build_megatron_adapter",
        step_method="report_megatron_iteration",
        step_arg="iteration",
        l1_metrics={"lm loss": 2.4, "grad-norm": 0.9},
        l2_metrics={"lm loss": 2.6, "grad-norm": 12.0},
        l3_metrics={"lm loss": 18.0, "grad-norm": 45.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="torchtitan",
        builder_name="build_torchtitan_adapter",
        step_method="report_torchtitan_step",
        l1_metrics={"loss_metrics/global_avg_loss": 2.3, "grad_norm": 0.8},
        l2_metrics={"loss_metrics/global_avg_loss": 2.7, "grad_norm": 11.5},
        l3_metrics={"loss_metrics/global_avg_loss": 15.0, "grad_norm": 40.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="deepspeed",
        builder_name="build_deepspeed_adapter",
        step_method="report_deepspeed_step",
        l1_metrics={"train_loss": 2.1, "global_grad_norm": 0.7},
        l2_metrics={"train_loss": 2.5, "global_grad_norm": 10.5},
        l3_metrics={"train_loss": 16.0, "global_grad_norm": 35.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="mlx_lm",
        builder_name="build_mlx_lm_adapter",
        step_method="report_mlx_step",
        l1_metrics={"train_loss": 1.8, "grad_norm": 0.8},
        l2_metrics={"train_loss": 2.1, "grad_norm": 12.0},
        l3_metrics={"train_loss": 14.0, "grad_norm": 38.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="diffusers",
        builder_name="build_diffusers_adapter",
        step_method="report_diffusers_step",
        l1_metrics={"flow_matching_loss": 0.35, "grad_norm": 0.7},
        l2_metrics={"flow_matching_loss": 0.42, "grad_norm": 11.0},
        l3_metrics={"flow_matching_loss": 6.5, "grad_norm": 35.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="lerobot",
        builder_name="build_lerobot_adapter",
        step_method="report_lerobot_step",
        l1_metrics={"l1_loss": 0.22, "grad_norm": 0.6, "eval/pc_success": 62.0},
        l2_metrics={"l1_loss": 0.25, "grad_norm": 12.5, "eval/pc_success": 62.0},
        l3_metrics={"l1_loss": 5.0, "grad_norm": 40.0, "eval/pc_success": 10.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="areal",
        builder_name="build_areal_adapter",
        step_method="report_areal_step",
        l1_metrics={"actor/loss": 0.45, "actor/kl": 0.02, "rollout/reward_mean": 0.55, "staleness/mean": 1.2},
        l2_metrics={"actor/loss": 0.48, "actor/kl": 0.35, "rollout/reward_mean": 0.55, "staleness/mean": 4.0},
        l3_metrics={"actor/loss": 1.20, "actor/kl": 11.0, "rollout/reward_mean": 0.15, "staleness/mean": 9.5},
    ),
    AdapterCertSpec(
        name="axolotl",
        builder_name="build_axolotl_callback",
        hf_callback=True,
        l1_metrics={"loss": 0.52, "kl": 0.02, "reward": 0.52},
        l2_metrics={"loss": 0.54, "kl": 0.35, "reward": 0.52},
        l3_metrics={"loss": 1.10, "kl": 12.0, "reward": 0.18},
    ),
    AdapterCertSpec(
        name="accelerate",
        builder_name="build_accelerate_adapter",
        step_method="report_accelerate_step",
        l1_metrics={"train_loss": 1.9, "grad_norm": 0.8},
        l2_metrics={"train_loss": 2.2, "grad_norm": 12.0},
        l3_metrics={"train_loss": 15.0, "grad_norm": 40.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="ray_train",
        builder_name="build_ray_train_adapter",
        step_method="report_ray_step",
        l1_metrics={"train_loss": 2.0, "grad_norm": 0.7},
        l2_metrics={"train_loss": 2.3, "grad_norm": 11.0},
        l3_metrics={"train_loss": 14.0, "grad_norm": 36.0},
        **_GRAD_NORM_SPEC_DEFAULTS,
    ),
    AdapterCertSpec(
        name="slime",
        builder_name="build_slime_adapter",
        step_method="report_slime_step",
        l1_metrics={"train/pg_loss": 0.42, "train/kl_loss": 0.02, "rollout/reward_mean": 0.56},
        l2_metrics={"train/pg_loss": 0.46, "train/kl_loss": 0.35, "rollout/reward_mean": 0.56},
        l3_metrics={"train/pg_loss": 1.40, "train/kl_loss": 12.0, "rollout/reward_mean": 0.14},
    ),
    AdapterCertSpec(
        name="tunix",
        builder_name="build_tunix_adapter",
        step_method="report_tunix_step",
        l1_metrics={"grpo/loss": 0.48, "grpo/kl": 0.02, "grpo/reward_mean": 0.54},
        l2_metrics={"grpo/loss": 0.52, "grpo/kl": 0.35, "grpo/reward_mean": 0.54},
        l3_metrics={"grpo/loss": 1.35, "grpo/kl": 11.5, "grpo/reward_mean": 0.16},
    ),
    AdapterCertSpec(
        name="twinkle",
        builder_name="build_twinkle_adapter",
        step_method="report_twinkle_step",
        l1_metrics={"loss:mean": 0.55, "kl:mean": 0.02, "reward:mean": 0.56},
        l2_metrics={"loss:mean": 0.58, "kl:mean": 0.35, "reward:mean": 0.56},
        l3_metrics={"loss:mean": 14.0, "kl:mean": 11.0, "reward:mean": 0.14},
    ),
)

ADAPTER_CERT_REGISTRY: dict[str, AdapterCertSpec] = {spec.name: spec for spec in ADAPTER_CERT_SPECS}
REGISTERED_ADAPTER_NAMES: tuple[str, ...] = ("pytrio", *(spec.name for spec in ADAPTER_CERT_SPECS), "foreign")

__all__ = [
    "ADAPTER_CERT_REGISTRY",
    "ADAPTER_CERT_SPECS",
    "REGISTERED_ADAPTER_NAMES",
    "AdapterCertSpec",
]
