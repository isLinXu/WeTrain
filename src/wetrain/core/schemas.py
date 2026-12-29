from __future__ import annotations

from typing import Any, Literal, TypedDict


class MetricsLayer(TypedDict, total=False):
    loss: float
    gradient_norm: float
    parameter_norm: float
    trainable_parameter_count: int
    adapter_parameter_count: int
    step_latency_ms: float
    throughput_samples_per_sec: float


class OptimizationLayer(TypedDict, total=False):
    loss: float
    gradient_norm: float
    learning_rate: float
    scheduler_last_lr: float
    parameter_norm: float
    parameter_update_magnitude: float
    scheduler_gamma: float


class RepresentationLayer(TypedDict, total=False):
    activation_abs_mean: float
    prediction_target_gap: float


class RuntimeLayer(TypedDict, total=False):
    device: str
    batch_size: float
    optimizer_param_groups: float
    scheduler_enabled: float
    active_adapter_count: float
    step_latency_ms: float
    throughput_samples_per_sec: float
    amp_enabled: float
    compile_enabled: float
    amp_requested: float
    compile_requested: float
    distributed_requested: float
    distributed_supported: float
    world_size: float
    rank: float
    model_dtype: str
    scheduler_name: str
    optimizer_name: str


class DataLayer(TypedDict, total=False):
    target_abs_mean: float
    input_abs_mean: float
    difficulty_scale: float
    hard_sample_weight: float
    mean_sample_weight: float


class DiagnosticsLayer(TypedDict, total=False):
    batch_size: int
    device: str
    mean_prediction: float
    mean_target: float
    frozen_parameter_names: list[str]
    active_adapters: dict[str, dict[str, float | int]]
    difficulty_scale: float
    hard_sample_weight: float
    step_latency_ms: float
    throughput_samples_per_sec: float
    amp_enabled: bool
    compile_enabled: bool
    distributed_requested: bool
    distributed_supported: bool
    world_size: int
    rank: int
    model_dtype: str
    scheduler_name: str
    scheduler_last_lr: float
    optimizer_name: str
    scheduler_gamma: float
    frozen_parameters: list[str]
    unfrozen_parameters: list[str]
    injected_adapters: list[str]
    removed_adapters: list[str]
    intervention_counts: dict[str, int]
    intervention_blocked_reason: str
    pending_rollbacks: int
    runtime_blackboard: dict[str, Any]
    runtime_coordination: dict[str, Any]
    agent_errors: list[dict[str, Any]]
    exception: str
    can_recover: bool
    execution_warning: str
    rollback: dict[str, Any]
    status: Literal["initialized", "running", "error", "failed", "goal_reached", "max_steps_reached"]
