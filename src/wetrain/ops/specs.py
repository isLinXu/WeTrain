from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.execution import ExecutionConfig
from ..core.goal import Goal
from ..governance import InterventionPolicy
from ..governance.rollback import RollbackPolicy


@dataclass(slots=True)
class ArtifactConfig:
    root: str
    enable_checkpoints: bool = True
    enable_memory: bool = True


@dataclass(slots=True)
class TorchModelSpec:
    module_type: str
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    children: list["TorchModelSpec"] = field(default_factory=list)
    state_dict: dict[str, Any] = field(default_factory=dict)
    codec_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.module_type, str) or not self.module_type.strip():
            raise ValueError("TorchModelSpec.module_type must be a non-empty string")
        if self.codec_id is not None and (
            not isinstance(self.codec_id, str) or not self.codec_id.strip() or self.codec_id != self.codec_id.strip()
        ):
            raise ValueError("TorchModelSpec.codec_id must be a non-empty, whitespace-trimmed string or null")
        if not isinstance(self.init_kwargs, dict) or any(not isinstance(key, str) for key in self.init_kwargs):
            raise TypeError("TorchModelSpec.init_kwargs must be a mapping with string keys")
        if self.codec_id is not None:
            _validate_json_value(self.init_kwargs, "TorchModelSpec.init_kwargs")
        if not isinstance(self.children, list):
            raise TypeError("TorchModelSpec.children must be a list")
        self.children = [self.from_dict(child) for child in self.children]
        if not isinstance(self.state_dict, dict) or any(not isinstance(key, str) for key in self.state_dict):
            raise TypeError("TorchModelSpec.state_dict must be a mapping with string keys")

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | "TorchModelSpec") -> "TorchModelSpec":
        if isinstance(payload, TorchModelSpec):
            return payload
        return cls(
            module_type=payload["module_type"],
            init_kwargs=dict(payload.get("init_kwargs", {})),
            children=[cls.from_dict(child) for child in payload.get("children", [])],
            state_dict=dict(payload.get("state_dict", {})),
            codec_id=payload.get("codec_id"),
        )


@dataclass(slots=True)
class TorchOptimizerSpec:
    optimizer_type: str
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    state_dict: dict[str, Any] = field(default_factory=dict)
    codec_id: str | None = None
    codec_config: dict[str, Any] = field(default_factory=dict)
    parameter_groups: list[list[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer_type, str) or not self.optimizer_type.strip():
            raise ValueError("TorchOptimizerSpec.optimizer_type must be a non-empty string")
        if not isinstance(self.init_kwargs, dict) or any(not isinstance(key, str) for key in self.init_kwargs):
            raise TypeError("TorchOptimizerSpec.init_kwargs must be a mapping with string keys")
        if not isinstance(self.state_dict, dict):
            raise TypeError("TorchOptimizerSpec.state_dict must be a mapping")
        if not isinstance(self.codec_config, dict) or any(not isinstance(key, str) for key in self.codec_config):
            raise TypeError("TorchOptimizerSpec.codec_config must be a mapping with string keys")
        if self.codec_id is None:
            if self.codec_config or self.parameter_groups:
                raise ValueError("TorchOptimizerSpec codec_config and parameter_groups require a codec_id")
            return
        if (
            not isinstance(self.codec_id, str)
            or not self.codec_id.strip()
            or self.codec_id != self.codec_id.strip()
        ):
            raise ValueError("TorchOptimizerSpec.codec_id must be a non-empty, whitespace-trimmed string or null")
        if self.init_kwargs:
            raise ValueError("Custom Torch optimizer specs must use codec_config instead of init_kwargs")
        if not self.state_dict:
            raise ValueError("Custom Torch optimizer specs must preserve optimizer state and parameter-group options")
        if not isinstance(self.parameter_groups, list) or not self.parameter_groups:
            raise ValueError("Custom Torch optimizer specs must declare parameter groups")
        seen: set[str] = set()
        for group_index, group in enumerate(self.parameter_groups):
            if not isinstance(group, list) or any(not isinstance(name, str) or not name for name in group):
                raise TypeError(f"TorchOptimizerSpec.parameter_groups[{group_index}] must be a list of names")
            if len(set(group)) != len(group):
                raise ValueError("TorchOptimizerSpec parameter names cannot repeat within a group")
            duplicates = seen.intersection(group)
            if duplicates:
                raise ValueError(f"TorchOptimizerSpec parameter names cannot occur in multiple groups: {sorted(duplicates)}")
            seen.update(group)
        _validate_json_value(self.codec_config, "TorchOptimizerSpec.codec_config")


@dataclass(slots=True)
class TorchSchedulerSpec:
    scheduler_type: str
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    state_dict: dict[str, Any] = field(default_factory=dict)
    codec_id: str | None = None
    codec_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.scheduler_type, str) or not self.scheduler_type.strip():
            raise ValueError("TorchSchedulerSpec.scheduler_type must be a non-empty string")
        if not isinstance(self.init_kwargs, dict) or any(not isinstance(key, str) for key in self.init_kwargs):
            raise TypeError("TorchSchedulerSpec.init_kwargs must be a mapping with string keys")
        if not isinstance(self.state_dict, dict) or any(not isinstance(key, str) for key in self.state_dict):
            raise TypeError("TorchSchedulerSpec.state_dict must be a mapping with string keys")
        if not isinstance(self.codec_config, dict) or any(not isinstance(key, str) for key in self.codec_config):
            raise TypeError("TorchSchedulerSpec.codec_config must be a mapping with string keys")
        if self.codec_id is None:
            if self.codec_config:
                raise ValueError("TorchSchedulerSpec.codec_config requires a codec_id")
            return
        if (
            not isinstance(self.codec_id, str)
            or not self.codec_id.strip()
            or self.codec_id != self.codec_id.strip()
        ):
            raise ValueError("TorchSchedulerSpec.codec_id must be a non-empty, whitespace-trimmed string or null")
        if self.init_kwargs:
            raise ValueError("Custom Torch scheduler specs must use codec_config instead of init_kwargs")
        if not self.state_dict:
            raise ValueError("Custom Torch scheduler specs must preserve scheduler state")
        _validate_json_value(self.codec_config, "TorchSchedulerSpec.codec_config")
        _validate_json_value(self.state_dict, f"TorchSchedulerSpec[{self.codec_id}].state_dict")


@dataclass(slots=True)
class TorchLossSpec:
    loss_type: str
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    codec_id: str | None = None
    state_dict: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.loss_type, str) or not self.loss_type.strip():
            raise ValueError("TorchLossSpec.loss_type must be a non-empty string")
        if not isinstance(self.init_kwargs, dict) or any(not isinstance(key, str) for key in self.init_kwargs):
            raise TypeError("TorchLossSpec.init_kwargs must be a mapping with string keys")
        if self.codec_id is not None:
            if (
                not isinstance(self.codec_id, str)
                or not self.codec_id.strip()
                or self.codec_id != self.codec_id.strip()
            ):
                raise ValueError("TorchLossSpec.codec_id must be a non-empty, whitespace-trimmed string or null")
            _validate_json_value(self.init_kwargs, "TorchLossSpec.init_kwargs")
        if not isinstance(self.state_dict, dict) or any(not isinstance(key, str) for key in self.state_dict):
            raise TypeError("TorchLossSpec.state_dict must be a mapping with string keys")


@dataclass(slots=True)
class TorchDatasetSpec:
    dataset_type: str
    tensors: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 1
    shuffle: bool = False
    config: dict[str, Any] = field(default_factory=dict)
    drop_last: bool = False
    codec_id: str | None = None
    codec_config: dict[str, Any] = field(default_factory=dict)
    length: int | None = None
    num_workers: int = 0
    pin_memory: bool = False
    timeout: float = 0.0
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    pin_memory_device: str = ""
    in_order: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_type, str) or not self.dataset_type.strip():
            raise ValueError("TorchDatasetSpec.dataset_type must be a non-empty string")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("TorchDatasetSpec.batch_size must be a positive integer")
        if not isinstance(self.shuffle, bool) or not isinstance(self.drop_last, bool):
            raise TypeError("TorchDatasetSpec shuffle and drop_last must be booleans")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError("TorchDatasetSpec.num_workers must be a non-negative integer")
        if not isinstance(self.pin_memory, bool) or not isinstance(self.persistent_workers, bool):
            raise TypeError("TorchDatasetSpec pin_memory and persistent_workers must be booleans")
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
            raise TypeError("TorchDatasetSpec.timeout must be a finite non-negative number")
        if not math.isfinite(float(self.timeout)) or self.timeout < 0:
            raise ValueError("TorchDatasetSpec.timeout must be a finite non-negative number")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("TorchDatasetSpec.persistent_workers requires num_workers > 0")
        if self.prefetch_factor is not None and (
            isinstance(self.prefetch_factor, bool)
            or not isinstance(self.prefetch_factor, int)
            or self.prefetch_factor < 1
        ):
            raise ValueError("TorchDatasetSpec.prefetch_factor must be a positive integer or null")
        if self.prefetch_factor is not None and self.num_workers == 0:
            raise ValueError("TorchDatasetSpec.prefetch_factor requires num_workers > 0")
        if not isinstance(self.pin_memory_device, str) or not isinstance(self.in_order, bool):
            raise TypeError("TorchDatasetSpec.pin_memory_device must be a string and in_order must be a boolean")
        if self.length is not None and (
            isinstance(self.length, bool) or not isinstance(self.length, int) or self.length < 1
        ):
            raise ValueError("TorchDatasetSpec.length must be a positive integer or null")
        if not isinstance(self.tensors, dict) or any(not isinstance(key, str) for key in self.tensors):
            raise TypeError("TorchDatasetSpec.tensors must be a mapping with string keys")
        if not isinstance(self.config, dict) or any(not isinstance(key, str) for key in self.config):
            raise TypeError("TorchDatasetSpec.config must be a mapping with string keys")
        if not isinstance(self.codec_config, dict) or any(not isinstance(key, str) for key in self.codec_config):
            raise TypeError("TorchDatasetSpec.codec_config must be a mapping with string keys")
        if self.codec_id is None:
            if self.codec_config:
                raise ValueError("TorchDatasetSpec.codec_config requires a codec_id")
        else:
            if (
                not isinstance(self.codec_id, str)
                or not self.codec_id.strip()
                or self.codec_id != self.codec_id.strip()
            ):
                raise ValueError("TorchDatasetSpec.codec_id must be a non-empty, whitespace-trimmed string or null")
            if self.tensors:
                raise ValueError("Custom Torch dataset specs must not inline tensor data")
            if self.length is None:
                raise ValueError("Custom Torch dataset specs must declare the expected dataset length")
            _validate_json_value(self.codec_config, "TorchDatasetSpec.codec_config")


@dataclass(slots=True)
class TorchAgentSpec:
    """JSON-native configuration for a built-in or explicitly registered Agent."""

    agent_type: str
    config: dict[str, Any] = field(default_factory=dict)
    children: list["TorchAgentSpec"] = field(default_factory=list)
    policy_adapter: dict[str, Any] | None = None
    codec_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.agent_type, str) or not self.agent_type.strip():
            raise ValueError("TorchAgentSpec.agent_type must be a non-empty string")
        if not isinstance(self.config, dict) or any(not isinstance(key, str) for key in self.config):
            raise TypeError("TorchAgentSpec.config must be a mapping with string keys")
        _validate_json_value(self.config, "TorchAgentSpec.config")
        if not isinstance(self.children, list):
            raise TypeError("TorchAgentSpec.children must be a list")
        self.children = [self.from_dict(child) for child in self.children]
        if self.policy_adapter is not None:
            if not isinstance(self.policy_adapter, dict) or any(
                not isinstance(key, str) for key in self.policy_adapter
            ):
                raise TypeError("TorchAgentSpec.policy_adapter must be an object or null")
            _validate_json_value(self.policy_adapter, "TorchAgentSpec.policy_adapter")
        if self.codec_id is not None and (
            not isinstance(self.codec_id, str) or not self.codec_id.strip() or self.codec_id != self.codec_id.strip()
        ):
            raise ValueError("TorchAgentSpec.codec_id must be a non-empty, whitespace-trimmed string or null")

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | "TorchAgentSpec") -> "TorchAgentSpec":
        if isinstance(payload, TorchAgentSpec):
            return cls(
                agent_type=payload.agent_type,
                config=dict(payload.config),
                children=list(payload.children),
                policy_adapter=(
                    dict(payload.policy_adapter) if payload.policy_adapter is not None else None
                ),
                codec_id=payload.codec_id,
            )
        if not isinstance(payload, dict):
            raise TypeError("TorchExecutionSpec.agents entries must be objects")
        extra = set(payload) - {"agent_type", "config", "children", "policy_adapter", "codec_id"}
        if extra:
            raise ValueError(f"TorchAgentSpec has unsupported fields: {sorted(extra)}")
        raw_children = payload.get("children", [])
        if not isinstance(raw_children, list):
            raise TypeError("TorchAgentSpec.children must be a list")
        return cls(
            agent_type=payload["agent_type"],
            config=dict(payload.get("config", {})),
            children=[cls.from_dict(child) for child in raw_children],
            policy_adapter=(
                dict(payload["policy_adapter"])
                if payload.get("policy_adapter") is not None
                else None
            ),
            codec_id=payload.get("codec_id"),
        )


@dataclass(slots=True)
class TorchExecutionSpec:
    experiment_name: str
    goal: Goal
    model: TorchModelSpec
    optimizer: TorchOptimizerSpec
    loss: TorchLossSpec
    dataset: TorchDatasetSpec
    execution: ExecutionConfig
    agents: list[TorchAgentSpec] = field(default_factory=list)
    intervention_policy: InterventionPolicy | None = None
    scheduler: TorchSchedulerSpec | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    artifacts: ArtifactConfig = field(default_factory=lambda: ArtifactConfig(root=str(Path("artifacts"))))
    rollback_policy: RollbackPolicy | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.rollback_policy is not None:
            payload["rollback_policy"] = self.rollback_policy.to_dict()
        return payload

    def to_json(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return output_path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TorchExecutionSpec":
        raw_agents = payload.get("agents", [])
        if not isinstance(raw_agents, list):
            raise TypeError("TorchExecutionSpec.agents must be a list")
        raw_policy = payload.get("intervention_policy")
        raw_rollback_policy = payload.get("rollback_policy")
        return cls(
            experiment_name=payload["experiment_name"],
            goal=Goal(**payload["goal"]),
            model=TorchModelSpec.from_dict(payload["model"]),
            optimizer=TorchOptimizerSpec(**payload["optimizer"]),
            scheduler=(
                TorchSchedulerSpec(**payload["scheduler"])
                if payload.get("scheduler") is not None
                else None
            ),
            loss=TorchLossSpec(**payload["loss"]),
            dataset=TorchDatasetSpec(**payload["dataset"]),
            execution=ExecutionConfig(**payload["execution"]),
            agents=[TorchAgentSpec.from_dict(agent) for agent in raw_agents],
            intervention_policy=(
                InterventionPolicy.from_dict(raw_policy)
                if raw_policy is not None and not isinstance(raw_policy, InterventionPolicy)
                else raw_policy
            ),
            rollback_policy=(
                RollbackPolicy.from_dict(raw_rollback_policy)
                if raw_rollback_policy is not None
                else None
            ),
            runtime=dict(payload.get("runtime", {})),
            artifacts=ArtifactConfig(**payload.get("artifacts", {"root": str(Path("artifacts"))})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "TorchExecutionSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _validate_json_value(value: Any, path: str) -> None:
    """Reject opaque Python objects before they can enter a spawned spec payload."""
    if value is None or type(value) in {str, bool, int}:
        return
    if type(value) is float:
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError(f"{path} must contain only finite numbers")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} object keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} contains a non-JSON value of type {type(value).__name__}")
