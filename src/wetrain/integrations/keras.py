"""Thin Keras 3 callback bridge for framework-owned training loops.

Keras owns ``fit()``, optimizer updates and native checkpoints. WeTrain observes
batch metrics, writes back only an explicitly governed scalar learning rate,
and propagates its cooperative stop decision to ``model.stop_training``.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from math import isclose
from numbers import Real
from typing import Any

from ..core.bridge import BridgeStepResult, GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, LearningRateBinding, NativeActionBinding, NativeControlBinding
from ._work_units import StepDataExtractor, try_extract_work_unit_data
from .foreign import ForeignTrainerAdapter


@lru_cache(maxsize=1)
def _keras_ops() -> Any | None:
    """Load Keras conversion helpers only when a native tensor needs conversion."""
    try:
        from keras import ops
    except ImportError:
        return None
    return ops


def _scalar(value: Any, *, name: str) -> float:
    """Convert eager scalar values from supported Keras backends to Python floats."""
    if callable(value):
        raise ValueError(f"Keras {name} must be a scalar value, not a schedule or callable")
    shape = getattr(value, "shape", None)
    if shape is not None and shape not in ((), []):
        raise ValueError(f"Keras {name} must be scalar; got shape {shape!r}")
    if not isinstance(value, Real):
        ops = _keras_ops()
        if ops is not None:
            try:
                value = ops.convert_to_numpy(value)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
    if not isinstance(value, Real):
        item = getattr(value, "item", None)
        if callable(item):
            value = item()
    if not isinstance(value, Real):
        try:
            backing_value = getattr(value, "value", None)
        except (AttributeError, RuntimeError, TypeError):
            backing_value = None
        if backing_value is not None and not callable(backing_value):
            value = backing_value
    if not isinstance(value, Real):
        try:
            numpy = getattr(value, "numpy", None)
        except (AttributeError, RuntimeError, TypeError):
            numpy = None
        if callable(numpy):
            try:
                value = numpy()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
    if not isinstance(value, Real):
        item = getattr(value, "item", None)
        if callable(item):
            value = item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Keras {name} must be a numeric scalar")
    return float(value)


def keras_learning_rate_binding(optimizer: Any) -> LearningRateBinding:
    """Bind a scalar, assignable Keras optimizer LR and reject schedules.

    Schedules derive their value from the optimizer iteration and have different
    control semantics. They remain observation-only; callers needing custom
    schedule control should provide a separate explicit binding.
    """
    native_lr = getattr(optimizer, "_learning_rate", None)
    if callable(native_lr):
        raise ValueError("Keras schedule-based learning_rate cannot be controlled by WeTrain")
    if not hasattr(optimizer, "learning_rate"):
        raise ValueError("Keras optimizer must expose learning_rate")

    def read() -> float:
        live_lr = optimizer.learning_rate
        if callable(live_lr):
            raise ValueError("Keras schedule-based learning_rate cannot be controlled by WeTrain")
        return _scalar(live_lr, name="learning_rate")

    def write(value: float) -> None:
        live_lr = optimizer.learning_rate
        assign = getattr(live_lr, "assign", None)
        if not callable(assign):
            raise ValueError("Keras optimizer learning_rate must expose assign() for governed write-back")
        assign(value)
        if not isclose(read(), value, rel_tol=1e-6, abs_tol=0.0):
            raise ValueError("Keras optimizer learning_rate readback did not match the requested value")

    binding = LearningRateBinding(read, write, "keras.optimizer.learning_rate")
    binding.current()  # Validate scalar shape and value before attaching it to a bridge.
    if not callable(getattr(optimizer.learning_rate, "assign", None)):
        raise ValueError("Keras optimizer learning_rate must expose assign() for governed write-back")
    return binding


def keras_optimizer_iterations(optimizer: Any) -> int:
    """Read the native optimizer update count used to align WeTrain observations."""
    if not hasattr(optimizer, "iterations"):
        raise ValueError("Keras optimizer must expose iterations for exact bridge-step alignment")
    value = _scalar(optimizer.iterations, name="optimizer.iterations")
    if value < 0 or not value.is_integer():
        raise ValueError("Keras optimizer.iterations must be a non-negative integer")
    return int(value)


class KerasWeTrainCallback:
    """Callback logic shared by the real Keras callback and dependency-free tests."""

    def __init__(
        self,
        adapter: ForeignTrainerAdapter,
        *,
        work_unit_extractor: StepDataExtractor | None = None,
    ) -> None:
        self.adapter = adapter
        self.work_unit_extractor = work_unit_extractor
        self.model: Any | None = None
        self.last_result: BridgeStepResult | None = None
        self._last_native_step: int | None = None
        self._goal_validation_metric_seen = False

    def set_model(self, model: Any) -> None:
        self.model = model

    def set_params(self, params: dict[str, Any]) -> None:
        del params

    def on_train_begin(self, logs: Mapping[str, Any] | None = None) -> None:
        del logs
        if self.model is None:
            raise RuntimeError("Keras callback was not attached to a model")
        optimizer = getattr(self.model, "optimizer", None)
        if optimizer is None:
            raise ValueError("Compile the Keras model with an optimizer before fit()")
        self._require_one_step_callback_cadence()
        if callable(getattr(optimizer, "_learning_rate", None)) and not self.adapter.apply_learning_rate:
            def reject_schedule_write(_value: float) -> None:
                raise ValueError("Keras schedule-based learning_rate is observation-only")

            self.adapter.learning_rate_binding = LearningRateBinding(
                lambda: _scalar(optimizer.learning_rate, name="learning_rate"),
                reject_schedule_write,
                "keras.optimizer.learning_rate.schedule_read_only",
            )
        else:
            self.adapter.learning_rate_binding = keras_learning_rate_binding(optimizer)
        self.adapter.learning_rate_binding.current()
        native_step = keras_optimizer_iterations(optimizer)
        if native_step > 0:
            self.adapter.restore_checkpoint(step=native_step)
            self.adapter.restore_native_controls()
        elif self.adapter.bridge.state.step != 0:
            raise RuntimeError(
                "WeTrain bridge already has progress but Keras optimizer starts at iteration 0; "
                "restore the matching native Keras checkpoint"
            )
        self._last_native_step = native_step

    def on_train_batch_end(self, batch: int, logs: Mapping[str, Any] | None = None) -> None:
        if self.model is None:
            raise RuntimeError("Keras callback was not attached to a model")
        optimizer = getattr(self.model, "optimizer", None)
        if optimizer is None or self.adapter.learning_rate_binding is None:
            raise RuntimeError("Keras callback did not bind a compiled optimizer at train begin")
        # The JAX trainer keeps optimizer variables in an external state tuple
        # between batches. Its sync hook attaches the just-completed state to
        # the model before a callback reads or mutates the optimizer.
        sync_native_state = getattr(self.model, "jax_state_sync", None)
        if callable(sync_native_state):
            sync_native_state()
        step = keras_optimizer_iterations(optimizer)
        previous = self._last_native_step
        if previous is None:
            raise RuntimeError("Keras callback did not bind its initial optimizer iteration")
        if step < previous:
            raise RuntimeError(
                f"Keras optimizer update count moved backwards from {previous} to {step}"
            )
        if step == previous:
            # Keras 3 keeps the public `iterations` count unchanged while gradients
            # accumulate, then increments it when the optimizer applies an update.
            # Do not turn those microbatches into WeTrain control steps.
            if self.last_result is not None and self.last_result.should_stop:
                self.model.stop_training = True
            return
        if step != previous + 1:
            raise RuntimeError(
                "Keras callback did not observe exactly one optimizer update; "
                "use steps_per_execution=1 and avoid skipped batch callbacks"
            )
        self._last_native_step = step
        metrics = _metric_scalars(logs or {})
        current_lr = self.adapter.current_learning_rate()
        validation_goal = self.adapter.bridge.goal.primary_metric.startswith("val_")
        work_data, work_error = try_extract_work_unit_data(
            self.work_unit_extractor,
            framework="keras",
            step=step,
            epoch=None,
            metrics=metrics,
            native_event={"batch": batch, "logs": logs or {}, "model": self.model},
        )
        report_diagnostics = {"keras_observation_phase": "train_batch"}
        if work_error is not None:
            report_diagnostics["_foreign_callback_preflight_error"] = work_error
        self.last_result = self.adapter.report_step(
            metrics,
            step=step,
            learning_rate=current_lr,
            run_agents=not validation_goal,
            diagnostics=report_diagnostics,
            framework="keras",
            save_checkpoint=False,
            data=work_data,
        )
        if self.last_result.should_stop:
            self.model.stop_training = True

    def on_epoch_end(self, epoch: int, logs: Mapping[str, Any] | None = None) -> None:
        if self.model is None:
            raise RuntimeError("Keras callback was not attached to a model")
        if self.adapter.learning_rate_binding is None:
            raise RuntimeError("Keras callback did not bind a compiled optimizer at train begin")

        metrics = {name: value for name, value in _metric_scalars(logs or {}).items() if name.startswith("val_")}
        primary_metric = self.adapter.bridge.goal.primary_metric
        validation_goal = primary_metric.startswith("val_") and primary_metric in metrics
        if not validation_goal:
            return
        self._goal_validation_metric_seen = True

        sync_native_state = getattr(self.model, "jax_state_sync", None)
        if callable(sync_native_state):
            sync_native_state()
        native_step = keras_optimizer_iterations(self.model.optimizer)
        if self._last_native_step is None or native_step != self._last_native_step:
            raise RuntimeError("Keras validation changed optimizer iterations outside the observed train loop")

        run_agents = not self.model.stop_training
        if self.last_result is not None and self.last_result.should_stop:
            run_agents = False
        self.last_result = self.adapter.report_evaluation(
            metrics,
            step=native_step,
            epoch=int(epoch) + 1,
            learning_rate=self.adapter.current_learning_rate(),
            run_agents=run_agents,
            diagnostics={"keras_observation_phase": "validation"},
            framework="keras",
        )
        if self.last_result.should_stop:
            self.model.stop_training = True

    def on_train_end(self, logs: Mapping[str, Any] | None = None) -> None:
        del logs
        primary_metric = self.adapter.bridge.goal.primary_metric
        if primary_metric.startswith("val_") and not self._goal_validation_metric_seen:
            self.adapter.bridge.state.diagnostics["keras_validation_metric_not_observed"] = primary_metric
        status = "goal_reached" if self.last_result is not None and self.last_result.goal_reached else None
        self.adapter.finish(status=status)

    def _require_one_step_callback_cadence(self) -> None:
        assert self.model is not None
        for name in ("steps_per_execution", "_steps_per_execution"):
            value = getattr(self.model, name, None)
            if value is None:
                continue
            count = int(_scalar(value, name=name))
            if count != 1:
                raise ValueError(
                    "Keras WeTrain control requires steps_per_execution=1 so every native update "
                    "is observed before the next update"
                )
        strategy = getattr(self.model, "distribute_strategy", None)
        replicas = getattr(strategy, "num_replicas_in_sync", 1)
        if isinstance(replicas, Real) and float(replicas) > 1:
            raise ValueError(
                "Keras multi-replica distribution is not supported by this callback; "
                "use a single-worker strategy"
            )


def _metric_scalars(logs: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in logs.items():
        try:
            metrics[str(key)] = _scalar(value, name=f"metric {key!r}")
        except (TypeError, ValueError):
            # Non-scalar diagnostic values are not part of the training state.
            continue
    return metrics


def build_keras_callback(
    bridge: GenericTrainingBridge,
    *,
    apply_learning_rate: bool = True,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    work_unit_extractor: StepDataExtractor | None = None,
) -> Any:
    """Create a Keras 3 Callback while keeping Keras an optional dependency.

    ``work_unit_extractor`` can declare the input work represented by each
    completed optimizer update; it receives the batch callback event.
    """
    adapter = ForeignTrainerAdapter(
        bridge=bridge,
        control_bindings=control_bindings or {},
        apply_learning_rate=apply_learning_rate,
        capability_name="keras3",
    )
    inner = KerasWeTrainCallback(adapter, work_unit_extractor=work_unit_extractor)
    try:
        from keras.callbacks import Callback
    except ImportError as exc:
        raise ImportError(
            "build_keras_callback requires Keras 3 and a configured backend; "
            "install `pip install -e '.[keras]'` and your selected backend"
        ) from exc

    class _KerasWeTrainCallback(Callback):  # type: ignore[misc, unused-ignore]
        def __init__(self) -> None:
            super().__init__()

        def set_model(self, model: Any) -> None:
            super().set_model(model)
            inner.set_model(model)

        def set_params(self, params: dict[str, Any]) -> None:
            super().set_params(params)
            inner.set_params(params)

        def on_train_begin(self, logs: Mapping[str, Any] | None = None) -> None:
            inner.on_train_begin(logs)

        def on_train_batch_end(self, batch: int, logs: Mapping[str, Any] | None = None) -> None:
            inner.on_train_batch_end(batch, logs)

        def on_epoch_end(self, epoch: int, logs: Mapping[str, Any] | None = None) -> None:
            inner.on_epoch_end(epoch, logs)

        def on_train_end(self, logs: Mapping[str, Any] | None = None) -> None:
            inner.on_train_end(logs)

        @property
        def adapter(self) -> ForeignTrainerAdapter:
            return inner.adapter

        @property
        def last_result(self) -> BridgeStepResult | None:
            return inner.last_result

    return _KerasWeTrainCallback()
