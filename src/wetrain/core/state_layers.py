from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from copy import deepcopy
from typing import Any

FieldType = type | tuple[type, ...]
_ATOMIC_VALUE_TYPES = (int, float, str, bool, bytes, type(None))


class TypedLayer(MutableMapping[str, Any]):
    """Dict-compatible state layer with optional runtime field validation."""

    def __init__(
        self,
        name: str,
        known_fields: Mapping[str, FieldType] | None = None,
        initial: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
        *,
        strict: bool = False,
    ) -> None:
        self._name = name
        self._known_fields = dict(known_fields or {})
        self._strict = strict
        self._data: dict[str, Any] = {}
        if initial is not None:
            self.update(dict(initial))

    @property
    def name(self) -> str:
        return self._name

    @property
    def strict(self) -> bool:
        return self._strict

    @property
    def known_fields(self) -> dict[str, FieldType]:
        return dict(self._known_fields)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __deepcopy__(self, memo: dict[int, Any]) -> "TypedLayer":
        cls = self.__class__
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned._name = self._name
        cloned._known_fields = self._known_fields
        cloned._strict = self._strict
        cloned._data = {
            k: (v if type(v) in _ATOMIC_VALUE_TYPES else deepcopy(v, memo))
            for k, v in self._data.items()
        }
        return cloned

    def __setitem__(self, key: str, value: Any) -> None:
        if self._strict and key not in self._known_fields:
            raise KeyError(
                f"[{self._name}] Unknown field '{key}'. Known fields: {sorted(self._known_fields)}"
            )
        expected = self._known_fields.get(key)
        if expected is not None and not isinstance(value, expected):
            warnings.warn(
                f"[{self._name}] Field '{key}' expected {self._type_name(expected)}, "
                f"got {type(value).__name__}",
                stacklevel=2,
            )
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TypedLayer):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return False

    def copy(self) -> dict[str, Any]:
        return dict(self._data)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def clone_empty(self) -> "TypedLayer":
        return TypedLayer(self._name, self._known_fields, strict=self._strict)

    def _type_name(self, expected: FieldType) -> str:
        if isinstance(expected, tuple):
            return " | ".join(item.__name__ for item in expected)
        return expected.__name__


Numeric = (int, float)
NumericNoBool = (int, float)

METRICS_FIELDS: dict[str, FieldType] = {
    "loss": NumericNoBool,
    "gradient_norm": NumericNoBool,
    "parameter_norm": NumericNoBool,
    "trainable_parameter_count": NumericNoBool,
    "adapter_parameter_count": NumericNoBool,
    "step_latency_ms": NumericNoBool,
    "throughput_samples_per_sec": NumericNoBool,
}

OPTIMIZATION_FIELDS: dict[str, FieldType] = {
    "loss": NumericNoBool,
    "gradient_norm": NumericNoBool,
    "learning_rate": NumericNoBool,
    "scheduler_last_lr": NumericNoBool,
    "parameter_norm": NumericNoBool,
    "parameter_update_magnitude": NumericNoBool,
    "scheduler_gamma": NumericNoBool,
}

REPRESENTATION_FIELDS: dict[str, FieldType] = {
    "activation_abs_mean": NumericNoBool,
    "prediction_target_gap": NumericNoBool,
}

RUNTIME_FIELDS: dict[str, FieldType] = {
    "device": str,
    "batch_size": Numeric,
    "optimizer_param_groups": Numeric,
    "scheduler_enabled": (int, float, bool),
    "active_adapter_count": Numeric,
    "step_latency_ms": NumericNoBool,
    "throughput_samples_per_sec": NumericNoBool,
    "amp_enabled": (int, float, bool),
    "compile_enabled": (int, float, bool),
    "amp_requested": (int, float, bool),
    "compile_requested": (int, float, bool),
    "distributed_requested": (int, float, bool),
    "distributed_supported": (int, float, bool),
    "world_size": Numeric,
    "rank": Numeric,
    "model_dtype": str,
    "scheduler_name": str,
    "optimizer_name": str,
}

DATA_FIELDS: dict[str, FieldType] = {
    "target_abs_mean": NumericNoBool,
    "input_abs_mean": NumericNoBool,
    "difficulty_scale": NumericNoBool,
    "hard_sample_weight": NumericNoBool,
    "mean_sample_weight": NumericNoBool,
    "work_units": NumericNoBool,
    "work_unit_name": str,
    "work_unit_scope": str,
}

DIAGNOSTICS_FIELDS: dict[str, FieldType] = {
    "batch_size": int,
    "device": str,
    "mean_prediction": NumericNoBool,
    "mean_target": NumericNoBool,
    "frozen_parameter_names": list,
    "active_adapters": dict,
    "difficulty_scale": NumericNoBool,
    "hard_sample_weight": NumericNoBool,
    "step_latency_ms": NumericNoBool,
    "throughput_samples_per_sec": NumericNoBool,
    "amp_enabled": bool,
    "compile_enabled": bool,
    "distributed_requested": bool,
    "distributed_supported": bool,
    "distributed_metric_sync": bool,
    "distributed_local_metrics": dict,
    "distributed_decision_broadcast": dict,
    "world_size": int,
    "rank": int,
    "model_dtype": str,
    "scheduler_name": str,
    "scheduler_last_lr": NumericNoBool,
    "optimizer_name": str,
    "scheduler_gamma": NumericNoBool,
    "frozen_parameters": list,
    "unfrozen_parameters": list,
    "injected_adapters": list,
    "removed_adapters": list,
    "intervention_counts": dict,
    "intervention_blocked_reason": str,
    "pending_rollbacks": int,
    "runtime_blackboard": dict,
    "runtime_coordination": dict,
    "agent_states": dict,
    "async_agent_stats": dict,
    "agent_errors": list,
    "exception": str,
    "can_recover": bool,
    "execution_warning": str,
    "rollback": dict,
}


def create_metrics_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("metrics", METRICS_FIELDS, initial, strict=strict)


def create_optimization_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("optimization", OPTIMIZATION_FIELDS, initial, strict=strict)


def create_representation_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("representation", REPRESENTATION_FIELDS, initial, strict=strict)


def create_runtime_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("runtime", RUNTIME_FIELDS, initial, strict=strict)


def create_data_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("data", DATA_FIELDS, initial, strict=strict)


def create_diagnostics_layer(initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    return TypedLayer("diagnostics", DIAGNOSTICS_FIELDS, initial, strict=strict)


def create_layer(name: str, initial: Mapping[str, Any] | None = None, *, strict: bool = False) -> TypedLayer:
    factories = {
        "metrics": create_metrics_layer,
        "optimization": create_optimization_layer,
        "representation": create_representation_layer,
        "runtime": create_runtime_layer,
        "data": create_data_layer,
        "diagnostics": create_diagnostics_layer,
    }
    try:
        return factories[name](initial, strict=strict)
    except KeyError as exc:
        raise ValueError(f"Unknown state layer: {name}") from exc
