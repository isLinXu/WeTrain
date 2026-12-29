"""Framework-neutral declarations for governed training control effects."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from typing import Any, cast

from ..ops.learning_rate import normalize_learning_rate
from .control_validation import normalize_data_weights, normalize_native_control_value
from .policy import canonical_action


class UnsupportedActionError(ValueError):
    """The attached training target cannot execute the requested action."""


@dataclass(frozen=True)
class ActionCapability:
    action: str
    supported: bool
    target: str
    reason: str = ""
    verification: str = "declared"
    write_point: str = "unspecified"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.action, str)
            or not self.action.strip()
            or self.action != self.action.strip()
            or type(self.supported) is not bool
        ):
            raise ValueError("ActionCapability requires a non-empty action and a boolean supported flag")
        if not isinstance(self.target, str) or not self.target.strip() or self.target != self.target.strip():
            raise ValueError("ActionCapability requires an execution target or 'none'")
        if not isinstance(self.reason, str):
            raise ValueError("Capability reason must be a string")
        if (
            not isinstance(self.write_point, str)
            or not self.write_point.strip()
            or self.write_point != self.write_point.strip()
        ):
            raise ValueError("Capability write_point must be a non-empty string")
        if self.supported and self.target == "none":
            raise ValueError("A supported action must have an execution target")
        if self.verification not in {"declared", "readback", "cooperative"}:
            raise ValueError("Unknown capability verification mode")
        object.__setattr__(self, "action", canonical_action(self.action))


@dataclass(frozen=True)
class BackendCapabilities:
    """A capability declaration is not a policy grant or proof of training quality."""

    name: str
    actions: tuple[ActionCapability, ...]
    loop_owner: str = "framework"
    checkpoint_owner: str = "framework"
    observed_fields: tuple[str, ...] = ()
    stop_contract: str = "unspecified"
    recovery_contract: str = "unspecified"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or self.name != self.name.strip():
            raise ValueError("BackendCapabilities requires a non-empty name")
        if self.loop_owner not in {"framework", "wetrain"} or self.checkpoint_owner not in {"framework", "wetrain"}:
            raise ValueError("Capability ownership must be framework or wetrain")
        if not isinstance(self.actions, (list, tuple)):
            raise TypeError("actions must be a list or tuple of ActionCapability values")
        if not isinstance(self.observed_fields, (list, tuple)):
            raise TypeError("observed_fields must be a list or tuple of field paths")
        object.__setattr__(self, "actions", tuple(self.actions))
        object.__setattr__(self, "observed_fields", tuple(self.observed_fields))
        if any(not isinstance(item, ActionCapability) for item in self.actions):
            raise TypeError("actions must contain ActionCapability values")
        if any(
            not isinstance(item, str) or not item.strip() or item != item.strip()
            for item in self.observed_fields
        ):
            raise ValueError("observed_fields must contain non-empty field paths")
        if len(self.observed_fields) != len(set(self.observed_fields)):
            raise ValueError("observed_fields must not contain duplicates")
        if (
            not isinstance(self.stop_contract, str)
            or not self.stop_contract.strip()
            or self.stop_contract != self.stop_contract.strip()
        ):
            raise ValueError("stop_contract must be a non-empty description")
        if (
            not isinstance(self.recovery_contract, str)
            or not self.recovery_contract.strip()
            or self.recovery_contract != self.recovery_contract.strip()
        ):
            raise ValueError("recovery_contract must be a non-empty description")
        names = [item.action for item in self.actions]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate canonical actions in backend capabilities")

    def for_action(self, action: str) -> ActionCapability:
        action = canonical_action(action)
        return next((item for item in self.actions if item.action == action),
                    ActionCapability(action, False, "none", "No execution target declared"))

    def require(self, action: str) -> None:
        capability = self.for_action(action)
        if not capability.supported:
            raise UnsupportedActionError(f"{self.name} cannot execute {capability.action}: {capability.reason}")

    def contract_issues(self) -> list[str]:
        """Return omissions that prevent a complete third-party integration contract.

        Construction remains backward compatible with schema-v1 declarations. Integrators can
        use this method to distinguish an executable action list from a fully documented runtime
        contract before advertising their backend as conformant.
        """
        issues: list[str] = []
        if not self.observed_fields:
            issues.append("observed_fields is empty")
        if self.stop_contract == "unspecified":
            issues.append("stop_contract is unspecified")
        if self.recovery_contract == "unspecified":
            issues.append("recovery_contract is unspecified")
        control_plane_only = {"record_report", "persist_memory"}
        stop_actions = {"stop_training", "early_stop"}
        for capability in self.actions:
            if not capability.supported:
                continue
            if capability.action in control_plane_only or capability.action in stop_actions:
                continue
            if capability.write_point == "unspecified":
                issues.append(f"{capability.action} write_point is unspecified")
        return issues

    def require_complete_contract(self) -> None:
        """Raise when required observation, write, stop, or recovery semantics are absent."""
        issues = self.contract_issues()
        if issues:
            detail = "; ".join(issues)
            raise ValueError(f"Incomplete backend contract for {self.name}: {detail}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "name": self.name,
            "loop_owner": self.loop_owner,
            "checkpoint_owner": self.checkpoint_owner,
            "observed_fields": list(self.observed_fields),
            "stop_contract": self.stop_contract,
            "recovery_contract": self.recovery_contract,
            "actions": [asdict(item) for item in self.actions],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BackendCapabilities":
        """Load schema-v1/v2 capability records; v1 omissions remain explicitly unspecified."""
        if not isinstance(payload, Mapping):
            raise TypeError("Backend capability payload must be a mapping")
        data = dict(payload)
        if any(not isinstance(key, str) for key in data):
            raise TypeError("Backend capability field names must be strings")
        version = data.get("schema_version", 1)
        if type(version) is not int or version not in {1, 2}:
            raise ValueError(f"Unsupported backend capability schema version: {version!r}")
        allowed_fields = {
            "schema_version",
            "name",
            "actions",
            "loop_owner",
            "checkpoint_owner",
            "observed_fields",
            "stop_contract",
            "recovery_contract",
        }
        unknown_fields = sorted(set(data) - allowed_fields)
        if unknown_fields:
            raise ValueError(f"Unknown backend capability fields: {', '.join(unknown_fields)}")
        raw_actions = data.get("actions", ())
        if not isinstance(raw_actions, (list, tuple)):
            raise TypeError("Backend capability actions must be a sequence")
        if any(not isinstance(item, Mapping) for item in raw_actions):
            raise TypeError("Each backend capability action must be a mapping")
        raw_observed_fields = data.get("observed_fields", ())
        if not isinstance(raw_observed_fields, (list, tuple)):
            raise TypeError("Backend capability observed_fields must be a sequence")
        actions = tuple(ActionCapability(**dict(item)) for item in raw_actions)
        return cls(
            name=data.get("name", ""),
            actions=actions,
            loop_owner=data.get("loop_owner", "framework"),
            checkpoint_owner=data.get("checkpoint_owner", "framework"),
            observed_fields=tuple(raw_observed_fields),
            stop_contract=data.get("stop_contract", "unspecified"),
            recovery_contract=data.get("recovery_contract", "unspecified"),
        )


@dataclass(frozen=True)
class LearningRateBinding:
    """Explicit native LR access for loops without optimizer.param_groups.

    The framework owns the model, optimizer state and updates. The write callback
    must update the LR actually consumed by the next native training step.
    """

    read: Callable[[], float]
    write: Callable[[float], None]
    target: str = "external.learning_rate"

    def __post_init__(self) -> None:
        if not callable(self.read) or not callable(self.write) or not isinstance(self.target, str) or not self.target:
            raise ValueError("LearningRateBinding requires read/write callbacks and a target name")

    def current(self) -> float:
        return normalize_learning_rate(self.read())


@dataclass(frozen=True)
class DataWeightsBinding:
    """Read/write/readback binding for named external data-source weights.

    The framework owns sampling and training. WeTrain writes a normalized weight
    mapping at the observation boundary and verifies native readback. A native
    input pipeline may already have prefetched batches, so integrations are
    responsible for defining when the new weights take effect.
    """

    read: Callable[[], Mapping[str, Any]]
    write: Callable[[dict[str, float]], None]
    target: str = "external.data_weights"

    @property
    def action(self) -> str:
        """The single governed action implemented by this binding."""
        return "adjust_data_weights"

    def __post_init__(self) -> None:
        if not callable(self.read) or not callable(self.write):
            raise ValueError("DataWeightsBinding requires read/write callbacks")
        if not isinstance(self.target, str) or not self.target or self.target == "none":
            raise ValueError("DataWeightsBinding requires a concrete target")

    def current(self) -> dict[str, float]:
        """Return a detached, normalized view of the native source weights."""
        return normalize_data_weights(self.read())

    def apply(self, requested: Mapping[str, Any]) -> dict[str, float]:
        """Write normalized weights and require matching native readback."""
        expected = normalize_data_weights(requested)
        self.write(dict(expected))
        actual = self.current()
        if expected.keys() != actual.keys() or any(
            not isclose(actual[name], expected[name], rel_tol=1e-6, abs_tol=1e-12)
            for name in expected
        ):
            raise ValueError("Native data-weight readback does not match the requested mapping")
        return actual


_NATIVE_NUMERIC_CONTROL_ACTIONS = frozenset({
    "adjust_max_grad_norm",
    "adjust_kl_coefficient",
    "adjust_entropy_coefficient",
    "adjust_scheduler_gamma",
    "set_data_curriculum",
    "set_hard_sample_weight",
})

_DEDICATED_NATIVE_ACTIONS = frozenset({
    "adjust_learning_rate",
    "adjust_data_weights",
    *_NATIVE_NUMERIC_CONTROL_ACTIONS,
    "switch_optimizer",
    "freeze_modules",
    "unfreeze_modules",
    "inject_lora",
    "remove_lora",
    "restore_checkpoint",
    "stop_training",
    "early_stop",
    "record_report",
    "persist_memory",
})


@dataclass(frozen=True)
class NativeControlBinding:
    """Read/write binding for a scalar control owned by a foreign training loop.

    The framework remains responsible for consuming the value in its next
    update. WeTrain verifies the setter through ``read`` before recording a
    successful external mutation. Learning rate has a specialized binding so
    optimizer parameter-group behavior remains explicit.
    """

    action: str
    read: Callable[[], Any]
    write: Callable[[float], None]
    target: str

    def __post_init__(self) -> None:
        if not isinstance(self.action, str) or not self.action:
            raise ValueError("NativeControlBinding requires a non-empty action")
        action = canonical_action(self.action)
        if action not in _NATIVE_NUMERIC_CONTROL_ACTIONS:
            raise ValueError(f"NativeControlBinding does not support scalar action {action!r}")
        if not callable(self.read) or not callable(self.write):
            raise ValueError("NativeControlBinding requires read/write callbacks")
        if not isinstance(self.target, str) or not self.target or self.target == "none":
            raise ValueError("NativeControlBinding requires a concrete target")
        object.__setattr__(self, "action", action)

    def current(self) -> float | None:
        """Read the live native scalar, allowing an unset value before first write."""
        raw = self.read()
        if raw is None:
            return None
        return normalize_native_control_value(self.action, raw)

    def apply(self, requested: float) -> float:
        """Write a scalar and require native readback before reporting success."""
        expected = normalize_native_control_value(self.action, requested)
        self.write(expected)
        actual = self.current()
        if actual is None or not isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(
                f"Native {self.action} readback does not match the requested value"
            )
        return actual


@dataclass(frozen=True)
class NativeActionBinding:
    """Explicit JSON-native binding for a framework-specific governed action.

    Use this when a framework control is not one of WeTrain's dedicated
    built-in actions. ``normalize`` must be deterministic and idempotent; its
    result is validated before governance and again before native write-back.
    The binding reads the live value after each write and requires an exact
    JSON-value readback match. A stable ``binding_id`` lets checkpoint restore
    reject a target whose semantics changed between runs.
    """

    action: str
    read: Callable[[], Mapping[str, Any]]
    write: Callable[[dict[str, Any]], None]
    normalize: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    target: str
    binding_id: str
    write_point: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.action, str)
            or not self.action.strip()
            or self.action != self.action.strip()
        ):
            raise ValueError("NativeActionBinding requires a trimmed, non-empty action")
        action = canonical_action(self.action)
        if action in _DEDICATED_NATIVE_ACTIONS:
            raise ValueError(f"NativeActionBinding cannot override dedicated action {action!r}")
        if not callable(self.read) or not callable(self.write) or not callable(self.normalize):
            raise ValueError("NativeActionBinding requires read/write/normalize callbacks")
        for field_name, value in (
            ("target", self.target),
            ("binding_id", self.binding_id),
            ("write_point", self.write_point),
        ):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"NativeActionBinding.{field_name} must be a trimmed, non-empty string")
        if self.target == "none":
            raise ValueError("NativeActionBinding requires a concrete target")
        object.__setattr__(self, "action", action)

    def normalize_value(self, requested: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(requested, Mapping):
            raise TypeError(f"{self.action} payload must be an object")
        source = _json_native_object(dict(requested), f"{self.action} payload")
        first = _json_native_object(self.normalize(source), f"{self.action} normalized payload")
        second = _json_native_object(self.normalize(deepcopy(first)), f"{self.action} normalized payload")
        if _canonical_json_value(first) != _canonical_json_value(second):
            raise ValueError(f"NativeActionBinding.normalize for {self.action} must be idempotent")
        return first

    def current(self) -> dict[str, Any]:
        current = self.read()
        if not isinstance(current, Mapping):
            raise TypeError(f"Native {self.action} read callback must return an object")
        return self.normalize_value(current)

    def apply(self, requested: Mapping[str, Any]) -> dict[str, Any]:
        expected = self.normalize_value(requested)
        self.write(deepcopy(expected))
        actual = self.current()
        if _canonical_json_value(actual) != _canonical_json_value(expected):
            raise ValueError(f"Native {self.action} readback does not match the requested value")
        return actual


def _json_native_object(value: Any, label: str) -> dict[str, Any]:
    """Copy an object made only from JSON values, rejecting coercive encodings."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")

    def clean(item: Any, path: str) -> Any:
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            if not isfinite(item):
                raise ValueError(f"{label} contains a non-finite number at {path}")
            return item
        if isinstance(item, list):
            return [clean(child, f"{path}[{index}]") for index, child in enumerate(item)]
        if isinstance(item, Mapping):
            normalized: dict[str, Any] = {}
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError(f"{label} contains a non-string key at {path}")
                normalized[key] = clean(child, f"{path}.{key}")
            return normalized
        raise ValueError(f"{label} contains a non-JSON value at {path}")

    normalized = clean(value, label)
    encoded = json.dumps(normalized, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return cast(dict[str, Any], json.loads(encoded))


def _canonical_json_value(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
