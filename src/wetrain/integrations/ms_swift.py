"""ModelScope MS-Swift integration (TrainerCallback + optional registry).

MS-Swift uses transformers-compatible callbacks and can also load callbacks
from ``swift.callbacks.mapping.callbacks_map`` via ``--callbacks``. WeTrain
provides both:

1. Programmatic: ``build_ms_swift_callback`` + ``trainer.add_callback``
2. Optional registry: ``register_ms_swift_callback()`` inserts a zero-arg
   callback class under key ``wetrain`` when ms-swift is installed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.bridge import GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from ._work_units import StepDataExtractor
from .foreign import ForeignTrainerAdapter
from .hf_trainer import (
    HFTrainerWeTrainCallback,
    attach_hf_trainer_callback,
    build_hf_trainer_callback,
)


@dataclass
class MSSwiftWeTrainCallback(HFTrainerWeTrainCallback):
    framework: str = "ms_swift"


SWIFT_CALLBACK_KEY = "wetrain"


def build_ms_swift_callback(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    log_every: int = 1,
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> Any:
    """Build a WeTrain callback for MS-Swift trainers."""
    return build_hf_trainer_callback(
        bridge,
        optimizer=optimizer,
        control_bindings=control_bindings,
        apply_learning_rate=apply_learning_rate,
        log_every=log_every,
        framework="ms_swift",
        work_unit_extractor=work_unit_extractor,
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )


def attach_ms_swift_callback(trainer: Any, callback: Any) -> Any:
    """Attach a WeTrain callback to an MS-Swift / HF trainer instance."""
    return attach_hf_trainer_callback(trainer, callback)


def make_ms_swift_callback_class(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    log_every: int = 1,
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> type:
    """Return a zero-arg TrainerCallback class bound to ``bridge``.

    Suitable for MS-Swift's ``callbacks_map`` which instantiates callbacks
    with ``CallbackClass()``.
    """
    try:
        from transformers import TrainerCallback
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "transformers is required to register an MS-Swift callback class. "
            "Install with: pip install transformers"
        ) from exc

    adapter = ForeignTrainerAdapter(
        bridge=bridge,
        optimizer=optimizer,
        control_bindings=control_bindings or {},
        apply_learning_rate=apply_learning_rate,
        capability_name="ms_swift",
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )
    inner = HFTrainerWeTrainCallback(
        adapter=adapter,
        framework="ms_swift",
        log_every=log_every,
        work_unit_extractor=work_unit_extractor,
    )

    class WeTrainSwiftCallback(TrainerCallback):  # type: ignore[misc, unused-ignore]
        def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_train_begin(args, state, control, **kwargs)

        def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_log(args, state, control, logs=logs, **kwargs)

        def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_step_end(args, state, control, **kwargs)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_evaluate(args, state, control, metrics=metrics, **kwargs)

        def on_save(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_save(args, state, control, **kwargs)

        def on_train_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return inner.on_train_end(args, state, control, **kwargs)

        @property
        def adapter(self) -> ForeignTrainerAdapter:
            return inner.adapter

        @property
        def last_result(self) -> Any:
            return inner.last_result

    WeTrainSwiftCallback.__name__ = "WeTrainSwiftCallback"
    WeTrainSwiftCallback.__qualname__ = "WeTrainSwiftCallback"
    return WeTrainSwiftCallback


def register_ms_swift_callback(
    bridge: GenericTrainingBridge,
    *,
    key: str = SWIFT_CALLBACK_KEY,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    log_every: int = 1,
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> str:
    """Register WeTrain into ``swift.callbacks.mapping.callbacks_map`` if present.

    After registration, CLI users can pass ``--callbacks wetrain`` (or ``key``).
    Returns the registry key. Raises ``ImportError`` when ms-swift is missing.
    """
    try:
        from swift.callbacks import mapping as swift_mapping
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "ms-swift is not installed. Install with: pip install ms-swift. "
            "Alternatively use build_ms_swift_callback() programmatically."
        ) from exc

    callbacks_map = getattr(swift_mapping, "callbacks_map", None)
    if not isinstance(callbacks_map, dict):
        raise RuntimeError("swift.callbacks.mapping.callbacks_map is missing or not a dict")
    callbacks_map[key] = make_ms_swift_callback_class(
        bridge,
        optimizer=optimizer,
        control_bindings=control_bindings,
        apply_learning_rate=apply_learning_rate,
        log_every=log_every,
        work_unit_extractor=work_unit_extractor,
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )
    return key


__all__ = [
    "MSSwiftWeTrainCallback",
    "SWIFT_CALLBACK_KEY",
    "attach_ms_swift_callback",
    "build_ms_swift_callback",
    "make_ms_swift_callback_class",
    "register_ms_swift_callback",
]
