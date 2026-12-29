"""Core coordination data types, defaults, and normalization helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, cast

from ...governance.policy import canonical_action

RESOURCE_BY_ACTION = {
    "adjust_learning_rate": "optimizer.learning_rate",
    "adjust_max_grad_norm": "optimizer.max_grad_norm",
    "adjust_kl_coefficient": "optimizer.kl_coefficient",
    "adjust_entropy_coefficient": "optimizer.entropy_coefficient",
    "switch_optimizer": "optimizer",
    "adjust_scheduler_gamma": "optimizer.scheduler",
    "freeze_modules": "model.parameters",
    "unfreeze_modules": "model.parameters",
    "inject_lora": "model.adapters",
    "remove_lora": "model.adapters",
    "set_data_curriculum": "data.curriculum",
    "set_hard_sample_weight": "data.sample_weights",
    "adjust_data_weights": "data.source_weights",
    "restore_checkpoint": "runtime.checkpoint",
    "stop_training": "runtime.control",
    "persist_memory": "memory.records",
    "record_report": "reports",
}

PRIORITY_BY_ACTION = {
    "restore_checkpoint": 0.95,
    "stop_training": 0.9,
    "persist_memory": 0.95,
    "record_report": 0.8,
    "adjust_learning_rate": 0.7,
    "set_data_curriculum": 0.65,
    "set_hard_sample_weight": 0.65,
    "freeze_modules": 0.6,
    "unfreeze_modules": 0.6,
    "inject_adapters": 0.6,
    "remove_adapters": 0.6,
    "switch_optimizer": 0.6,
    "set_scheduler_gamma": 0.6,
}


def load_coordination_config(config: dict[str, Any] | None = None) -> tuple[dict[str, str], dict[str, float]]:
    """Load coordination configuration from a dict, falling back to defaults.

    This replaces hard-coded RESOURCE_BY_ACTION / PRIORITY_BY_ACTION with
    a configuration-driven approach. Users can override any action's resource
    mapping or priority via the config dict.

    Args:
        config: Optional dict with keys ``"resource_by_action"`` and/or
                ``"priority_by_action"``, each mapping action names to values.

    Returns:
        Tuple of (resource_by_action, priority_by_action) dicts.

    Usage::

        resource_map, priority_map = load_coordination_config({
            "resource_by_action": {"my_custom_action": "model.custom"},
            "priority_by_action": {"my_custom_action": 0.8},
        })
    """
    resource_by_action = _canonicalize_action_map(RESOURCE_BY_ACTION)
    priority_by_action = _canonicalize_action_map(PRIORITY_BY_ACTION)
    if config is not None:
        resource_by_action.update(_canonicalize_action_map(config.get("resource_by_action", {}) or {}))
        priority_by_action.update(_canonicalize_action_map(config.get("priority_by_action", {}) or {}))
    for action, resource in resource_by_action.items():
        if not isinstance(resource, str) or not resource.strip():
            raise ValueError(f"resource for {action!r} must be a non-empty string")
    for action, priority in priority_by_action.items():
        priority_by_action[action] = normalize_priority(
            priority,
            error=f"priority for {action!r} must be a finite non-negative number",
        )
    return resource_by_action, priority_by_action


@dataclass(slots=True)
class RuntimeAgentIntent:
    agent: Any
    agent_name: str
    action: str
    reason: str
    payload: dict[str, Any]
    step: int
    decision: Any
    priority: float
    resource: str
    observed_step: int | None = None
    min_lr: float | None = None
    timeline_id: str | None = None
    contributors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent_name,
            "action": self.action,
            "reason": self.reason,
            "payload": dict(self.payload),
            "step": self.step,
            "priority": self.priority,
            "resource": self.resource,
            "observed_step": self.observed_step,
            "execution_path": list(getattr(self.decision, "execution_path", ())),
            **({"min_lr": self.min_lr} if self.min_lr is not None else {}),
            **({"timeline_id": self.timeline_id} if self.timeline_id is not None else {}),
            **({"contributors": list(self.contributors)} if len(self.contributors) > 1 else {}),
        }


@dataclass(slots=True)
class RuntimeConflict:
    step: int
    resource: str
    selected: RuntimeAgentIntent
    blocked: list[RuntimeAgentIntent]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "resource": self.resource,
            "selected": self.selected.to_dict(),
            "blocked": [intent.to_dict() for intent in self.blocked],
        }


@dataclass(slots=True)
class RuntimeDeferral:
    """Explain intents deferred by an explicit coordination policy."""

    step: int
    resource: str
    deferred: list[RuntimeAgentIntent]
    reason: str
    minimum_priority: float
    highest_priority: float
    phase: str = "runtime"

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "resource": self.resource,
            "deferred": [intent.to_dict() for intent in self.deferred],
            "reason": self.reason,
            "minimum_priority": self.minimum_priority,
            "highest_priority": self.highest_priority,
            "phase": self.phase,
        }


@dataclass(slots=True)
class RuntimeCoordinationResult:
    selected: list[RuntimeAgentIntent] = field(default_factory=list)
    deferred: list[RuntimeAgentIntent] = field(default_factory=list)
    merged: list[RuntimeAgentIntent] = field(default_factory=list)
    conflicts: list[RuntimeConflict] = field(default_factory=list)
    deferrals: list[RuntimeDeferral] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [intent.to_dict() for intent in self.selected],
            "deferred": [intent.to_dict() for intent in self.deferred],
            "merged": [intent.to_dict() for intent in self.merged],
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "deferrals": [deferral.to_dict() for deferral in self.deferrals],
            "conflict_count": len(self.conflicts),
        }


@dataclass(slots=True)
class CoordinationResolution:
    selected: list[RuntimeAgentIntent] = field(default_factory=list)
    deferred: list[RuntimeAgentIntent] = field(default_factory=list)
    merged: list[RuntimeAgentIntent] = field(default_factory=list)
    conflicts: list[RuntimeConflict] = field(default_factory=list)
    deferrals: list[RuntimeDeferral] = field(default_factory=list)


def _qualified_type_name(instance: Any) -> str:
    cls = type(instance)
    return f"{cls.__module__}.{cls.__qualname__}"


def _normalize_json_mapping(value: Any, label: str) -> dict[str, Any]:
    """Validate and copy a strict JSON-native object without key coercion."""
    if not isinstance(value, dict):
        raise ValueError(f"Resume failed: {label} must be an object")

    def validate(item: Any, path: str) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not isfinite(item):
                raise ValueError(f"Resume failed: {label} contains a non-finite number at {path}")
            return
        if isinstance(item, list):
            for index, child in enumerate(item):
                validate(child, f"{path}[{index}]")
            return
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError(f"Resume failed: {label} contains a non-string key at {path}")
                validate(child, f"{path}.{key}")
            return
        raise ValueError(f"Resume failed: {label} contains a non-JSON value at {path}")

    validate(value, label)
    try:
        normalized = json.loads(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return cast(dict[str, Any], normalized)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Resume failed: {label} is not JSON serializable") from exc


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _canonicalize_action_map(mapping: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for action, value in mapping.items():
        if not isinstance(action, str) or not action.strip():
            raise ValueError("coordination action names must be non-empty strings")
        canonical = canonical_action(action)
        if canonical in normalized and normalized[canonical] != value:
            raise ValueError(f"conflicting coordination entries for canonical action {canonical!r}")
        normalized[canonical] = value
    return normalized


def normalize_priority(value: Any, *, error: str) -> float:
    """Return a finite, non-negative numeric priority or fail closed."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(error)
    try:
        priority = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not isfinite(priority) or priority < 0:
        raise ValueError(error)
    return priority


def _normalize_learning_rate(value: Any) -> float:
    """Require an explicit finite numeric LR before conflict resolution or merge."""
    if value is None or isinstance(value, (bool, str, bytes, complex)):
        raise ValueError("adjust_learning_rate requires a finite numeric learning_rate")
    try:
        learning_rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("adjust_learning_rate requires a finite numeric learning_rate") from exc
    if not isfinite(learning_rate):
        raise ValueError("adjust_learning_rate requires a finite numeric learning_rate")
    return learning_rate


def overlapping_resource_scope(left: str, right: str) -> str | None:
    if left == right:
        return left
    if left.startswith(f"{right}."):
        return right
    if right.startswith(f"{left}."):
        return left
    return None
