from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

from .state_layers import (
    TypedLayer,
    create_data_layer,
    create_diagnostics_layer,
    create_layer,
    create_metrics_layer,
    create_optimization_layer,
    create_representation_layer,
    create_runtime_layer,
)

Numeric = int | float
HistoryPoint = tuple[int, float]
CategoricalHistoryPoint = tuple[int, str]
_LAYER_NAMES = ("metrics", "optimization", "representation", "runtime", "data", "diagnostics")
_LAYER_ATTRS = frozenset(_LAYER_NAMES)


@dataclass(slots=True)
class StateHistoryConfig:
    enabled: bool = True
    layers: set[str] = field(
        default_factory=lambda: {"metrics", "optimization", "representation", "runtime", "data"}
    )
    include_scalars: bool = True
    max_points: int | None = None

    def allows_layer(self, name: str) -> bool:
        return self.enabled and name in self.layers

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "layers": sorted(self.layers),
            "include_scalars": self.include_scalars,
            "max_points": self.max_points,
        }


@dataclass
class TrainingState:
    """Structured training state exposed to agents and timelines."""

    step: int = 0
    epoch: int = 0
    status: str = "initialized"
    metrics: TypedLayer = field(default_factory=create_metrics_layer)
    optimization: TypedLayer = field(default_factory=create_optimization_layer)
    representation: TypedLayer = field(default_factory=create_representation_layer)
    runtime: TypedLayer = field(default_factory=create_runtime_layer)
    data: TypedLayer = field(default_factory=create_data_layer)
    learning_rate: float | None = None
    best_metric: float | None = None
    goal_progress: float | None = None
    diagnostics: TypedLayer = field(default_factory=create_diagnostics_layer)
    history: dict[str, list[HistoryPoint]] = field(default_factory=dict)
    categorical_history: dict[str, list[CategoricalHistoryPoint]] = field(default_factory=dict)
    history_config: StateHistoryConfig = field(default_factory=StateHistoryConfig)
    # Process-local observation provenance; never restored from a checkpoint.
    timeline_id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False, compare=False)
    # Metric keys freshly reported on the current step (None when not tracked, e.g. manual states).
    updated_metrics: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False)
    _layer_map: ChainMap[str, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.coerce_layers()
        self._rebuild_layer_map()

    def __deepcopy__(self, memo: dict[int, Any]) -> "TrainingState":
        cls = self.__class__
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        _set = object.__setattr__
        _set(cloned, "step", self.step)
        _set(cloned, "epoch", self.epoch)
        _set(cloned, "status", self.status)
        _set(cloned, "metrics", deepcopy(self.metrics, memo))
        _set(cloned, "optimization", deepcopy(self.optimization, memo))
        _set(cloned, "representation", deepcopy(self.representation, memo))
        _set(cloned, "runtime", deepcopy(self.runtime, memo))
        _set(cloned, "data", deepcopy(self.data, memo))
        _set(cloned, "learning_rate", self.learning_rate)
        _set(cloned, "best_metric", self.best_metric)
        _set(cloned, "goal_progress", self.goal_progress)
        _set(cloned, "diagnostics", deepcopy(self.diagnostics, memo))
        # History elements are immutable (int, float)/(int, str) tuples; shallow list
        # copies isolate mutations in C-speed without O(N) per-tuple deepcopy overhead.
        _set(cloned, "history", {k: list(v) for k, v in self.history.items()})
        _set(cloned, "categorical_history", {k: list(v) for k, v in self.categorical_history.items()})
        _set(
            cloned,
            "history_config",
            StateHistoryConfig(
                enabled=self.history_config.enabled,
                layers=set(self.history_config.layers),
                include_scalars=self.history_config.include_scalars,
                max_points=self.history_config.max_points,
            ),
        )
        _set(cloned, "timeline_id", self.timeline_id)
        _set(cloned, "updated_metrics", self.updated_metrics)
        _set(cloned, "_layer_map", None)
        cloned._rebuild_layer_map()
        return cloned

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _LAYER_ATTRS:
            if not isinstance(value, TypedLayer):
                value = self._coerce_layer(name, value)
        object.__setattr__(self, name, value)
        if name in _LAYER_ATTRS and self._layers_ready():
            self._rebuild_layer_map()

    def _layers_ready(self) -> bool:
        return all(hasattr(self, layer) for layer in _LAYER_ATTRS)

    def _rebuild_layer_map(self) -> None:
        self._layer_map = ChainMap(*(getattr(self, name) for name in _LAYER_NAMES))

    def coerce_layers(self) -> None:
        self.metrics = self._coerce_layer("metrics", self.metrics)
        self.optimization = self._coerce_layer("optimization", self.optimization)
        self.representation = self._coerce_layer("representation", self.representation)
        self.runtime = self._coerce_layer("runtime", self.runtime)
        self.data = self._coerce_layer("data", self.data)
        self.diagnostics = self._coerce_layer("diagnostics", self.diagnostics)
        self._rebuild_layer_map()

    def metric(self, name: str, default: float | None = None) -> float | None:
        return cast(float | None, self.metrics.get(name, default))

    def metric_is_fresh(self, name: str) -> bool:
        """Return whether ``name`` was reported on the current step.

        When ``updated_metrics`` is ``None`` (e.g. a manually constructed
        :class:`TrainingState`), any metric present in ``self.metrics`` is
        treated as fresh for backwards compatibility.
        """
        if self.updated_metrics is None:
            return name in self.metrics
        return name in self.updated_metrics

    def native_action_control(self, action: str) -> dict[str, Any] | None:
        """Return a detached observation of a bound foreign native action.

        The result contains the stable ``binding_id`` and the last observed
        JSON-object ``value``. ``None`` means that this action has not been
        observed in the current state. Returning a deep copy keeps an Agent
        from changing runtime diagnostics through an observation reference.
        """
        if not isinstance(action, str) or not action.strip() or action != action.strip():
            raise ValueError("action must be a trimmed, non-empty action name")
        controls = self.diagnostics.get("foreign_native_action_controls")
        if controls is None:
            return None
        if not isinstance(controls, Mapping):
            raise ValueError("foreign native action controls must be a mapping")
        if action not in controls:
            return None
        observation = controls[action]
        if not isinstance(observation, Mapping):
            raise ValueError(f"native action observation for {action!r} must be a mapping")
        binding_id = observation.get("binding_id")
        value = observation.get("value")
        if (
            not isinstance(binding_id, str)
            or not binding_id.strip()
            or binding_id != binding_id.strip()
        ):
            raise ValueError(f"native action observation for {action!r} has no binding identity")
        if not isinstance(value, Mapping):
            raise ValueError(f"native action observation for {action!r} has no object value")
        return {"binding_id": binding_id, "value": deepcopy(dict(value))}

    def advance_timeline(self) -> None:
        """Invalidate observations made before a restore or external rewind."""
        self.timeline_id = uuid4().hex

    def query(self, name: str, aggregation: str | None = None, window: int | None = None) -> Any:
        if aggregation is not None:
            return self._query_history(name, aggregation=aggregation, window=window)
        layer_map = self._layer_map
        if layer_map is not None and name in layer_map:
            return layer_map[name]
        if hasattr(self, name):
            return getattr(self, name)
        return None

    def metric_history(self, name: str) -> list[HistoryPoint] | None:
        """Resolve history through the source currently selected for ``name``.

        Qualified names always select their exact source. For unqualified names,
        the current field-precedence source wins when its qualified history exists.
        A legacy alias is used only when no conflicting qualified source proves it
        came from another layer; otherwise the series is ambiguous and returns None.
        Historical-only snapshots without a current field retain layered fallback.
        """
        if "." in name:
            return self.history.get(name)

        current_source = next(
            (layer_name for layer_name in _LAYER_NAMES if name in getattr(self, layer_name)),
            None,
        )
        if current_source is not None:
            source_series = self.history.get(f"{current_source}.{name}")
            if source_series is not None:
                return source_series
            alias = self.history.get(name)
            if alias is None:
                return None
            if any(
                self.history.get(f"{layer_name}.{name}") is not None
                for layer_name in _LAYER_NAMES
                if layer_name != current_source
            ):
                return None
            return alias

        if hasattr(self, name):
            return self.history.get(name)
        for layer_name in _LAYER_NAMES:
            series = self.history.get(f"{layer_name}.{name}")
            if series is not None:
                return series
        return self.history.get(name)

    def record_history(self, step: int | None = None) -> None:
        if not self.history_config.enabled:
            return
        current_step = self.step if step is None else step
        seen: set[str] = set()
        for layer_name in _LAYER_NAMES:
            values = getattr(self, layer_name)
            for key, value in values.items():
                # Resolve before filtering: an excluded/non-numeric primary
                # field must not promote a different layer into its alias.
                is_primary = key not in seen
                seen.add(key)
                if (
                    layer_name == "data"
                    and key in {"work_unit_name", "work_unit_scope"}
                    and isinstance(value, str)
                    and self.history_config.allows_layer(layer_name)
                ):
                    self._append_categorical_history(f"{layer_name}.{key}", current_step, value)
                    continue
                if not self.history_config.allows_layer(layer_name) or not self._is_numeric(value):
                    continue
                if is_primary:
                    self._append_history(key, current_step, float(value))
                self._append_history(f"{layer_name}.{key}", current_step, float(value))

        if self.history_config.include_scalars:
            for key in ("learning_rate", "best_metric", "goal_progress"):
                value = getattr(self, key)
                if key not in seen and self._is_numeric(value):
                    self._append_history(key, current_step, float(value))

    def _append_history(self, name: str, step: int, value: float) -> None:
        series = self.history.setdefault(name, [])
        if series and series[-1][0] == step:
            series[-1] = (step, value)
            return
        series.append((step, value))
        if self.history_config.max_points is not None and self.history_config.max_points >= 0:
            overflow = len(series) - self.history_config.max_points
            if overflow > 0:
                del series[:overflow]

    def _append_categorical_history(self, name: str, step: int, value: str) -> None:
        series = self.categorical_history.setdefault(name, [])
        if series and series[-1][0] == step:
            series[-1] = (step, value)
            return
        series.append((step, value))
        if self.history_config.max_points is not None and self.history_config.max_points >= 0:
            overflow = len(series) - self.history_config.max_points
            if overflow > 0:
                del series[:overflow]

    def _query_history(self, name: str, *, aggregation: str, window: int | None = None) -> float | None:
        series = self.metric_history(name)
        if not series:
            return None

        selected = series[-window:] if window is not None and window > 0 else series
        if not selected:
            return None
        values = [value for _, value in selected]
        normalized = aggregation.lower()
        if normalized in {"mean", "sliding_mean"}:
            return sum(values) / len(values)
        if normalized == "min":
            return min(values)
        if normalized == "max":
            return max(values)
        if normalized == "last":
            return values[-1]
        if normalized == "delta":
            return values[-1] - values[0]
        if normalized == "trend":
            return (values[-1] - values[0]) / max(len(values) - 1, 1)
        if normalized in {"std", "stddev"}:
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            return float(variance**0.5)
        if normalized in {"var", "variance"}:
            mean = sum(values) / len(values)
            return sum((v - mean) ** 2 for v in values) / len(values)
        if normalized == "cv":
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            return float(variance**0.5) / max(abs(mean), 1e-8)
        raise ValueError(f"Unsupported state aggregation: {aggregation}")

    @staticmethod
    def _is_numeric(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def _coerce_layer(self, name: str, value: TypedLayer | Mapping[str, Any]) -> TypedLayer:
        if isinstance(value, TypedLayer):
            return value
        return create_layer(name, dict(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "epoch": self.epoch,
            "status": self.status,
            "metrics": self._layer_to_dict(self.metrics),
            "optimization": self._layer_to_dict(self.optimization),
            "representation": self._layer_to_dict(self.representation),
            "runtime": self._layer_to_dict(self.runtime),
            "data": self._layer_to_dict(self.data),
            "learning_rate": self.learning_rate,
            "best_metric": self.best_metric,
            "goal_progress": self.goal_progress,
            "diagnostics": self._layer_to_dict(self.diagnostics),
            "history": {name: list(series) for name, series in self.history.items()},
            "categorical_history": {
                name: list(series) for name, series in self.categorical_history.items()
            },
            "history_config": self.history_config.to_dict(),
        }

    def _layer_to_dict(self, value: TypedLayer) -> dict[str, Any]:
        return value.to_dict()
