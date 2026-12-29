"""PyTorch Lightning callback integration with exact WeTrain sidecar recovery."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..core.bridge import BridgeStepResult
from ..governance import canonical_action
from ._work_units import StepDataExtractor, try_extract_work_unit_data
from .foreign import ForeignTrainerAdapter

_SIDECAR_MARKER = "wetrain_control_checkpoint"
MetricExtractor = Callable[[Any, Any, Any, Any, int], Mapping[str, Any]]


@dataclass
class _LightningWeTrainCallbackCore:
    adapter: ForeignTrainerAdapter
    metric_extractor: MetricExtractor | None = None
    work_unit_extractor: StepDataExtractor | None = None
    last_result: BridgeStepResult | None = field(default=None, init=False)
    _last_step: int = field(default=0, init=False, repr=False)
    _goal_validation_metric_seen: bool = field(default=False, init=False, repr=False)

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self._bind_optimizer(trainer)
        self._guard_unsynchronized_lr_schedulers(trainer)
        native_step = _counter(getattr(trainer, "global_step", None), "global_step")
        if native_step != self.adapter.bridge.state.step:
            raise RuntimeError(
                "Lightning native progress does not match the restored WeTrain sidecar; "
                "resume with a matching full Trainer checkpoint"
            )
        self.adapter.restore_native_controls()
        self._last_step = native_step
        primary = self.adapter.bridge.goal.primary_metric
        self._goal_validation_metric_seen = self.adapter.bridge.state.metric(primary) is not None

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._bind_optimizer(trainer)
        step = _counter(getattr(trainer, "global_step", None), "global_step")
        if step < self._last_step:
            raise RuntimeError(
                f"Lightning global_step moved backwards from {self._last_step} to {step}"
            )
        if step == self._last_step:
            return
        optimizer_count = _native_optimizer_count(trainer)
        update_gap = step - self._last_step
        if update_gap > optimizer_count:
            raise RuntimeError(
                f"Lightning global_step advanced by {update_gap} since the previous batch boundary, "
                f"but only {optimizer_count} optimizer(s) are configured; "
                "check for missed callbacks or multiple updates per optimizer in one batch"
            )

        metrics = self._metrics(trainer, pl_module, outputs, batch, batch_idx)
        primary = self.adapter.bridge.goal.primary_metric
        learning_rate = self.adapter.current_learning_rate()
        epoch = getattr(trainer, "current_epoch", None)
        observed_epoch = int(epoch) if isinstance(epoch, int) else None
        work_data, work_error = try_extract_work_unit_data(
            self.work_unit_extractor,
            framework="pytorch-lightning",
            step=step,
            epoch=observed_epoch,
            metrics=metrics,
            native_event={
                "trainer": trainer,
                "pl_module": pl_module,
                "outputs": outputs,
                "batch": batch,
                "batch_idx": batch_idx,
            },
        )
        self.last_result = self.adapter.report_step(
            metrics,
            step=step,
            epoch=observed_epoch,
            learning_rate=learning_rate,
            run_agents=primary in metrics,
            save_checkpoint=False,
            framework="pytorch-lightning",
            data=work_data,
            diagnostics=(
                {"_foreign_callback_preflight_error": work_error}
                if work_error is not None
                else None
            ),
        )
        self._last_step = step
        if self.last_result.should_stop:
            trainer.should_stop = True

    def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
        """Observe aggregated validation metrics before the next native update."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._bind_optimizer(trainer)
        step = _counter(getattr(trainer, "global_step", None), "global_step")
        if step != self._last_step:
            raise RuntimeError(
                f"Lightning validation global_step {step} does not match the last observed update "
                f"{self._last_step}"
            )

        metrics = self._validation_metrics(trainer)
        if not metrics:
            return

        primary = self.adapter.bridge.goal.primary_metric
        if primary in metrics:
            self._goal_validation_metric_seen = True
        learning_rate = self.adapter.current_learning_rate()
        epoch = getattr(trainer, "current_epoch", None)
        observed_epoch = int(epoch) if isinstance(epoch, int) else None
        observed_lr = learning_rate
        if primary in metrics:
            self.last_result = self.adapter.report_evaluation(
                metrics,
                step=step,
                epoch=observed_epoch,
                learning_rate=observed_lr,
                run_agents=not bool(getattr(trainer, "should_stop", False)),
                diagnostics={"lightning_observation_phase": "validation"},
                framework="pytorch-lightning",
            )
        else:
            self.last_result = self.adapter.report_step(
                metrics,
                step=step,
                epoch=observed_epoch,
                learning_rate=observed_lr,
                run_agents=False,
                save_checkpoint=False,
                diagnostics={
                    "observation_kind": "evaluation",
                    "lightning_observation_phase": "validation",
                },
                framework="pytorch-lightning",
            )
        if self.last_result.should_stop:
            trainer.should_stop = True

    def on_save_checkpoint(self, trainer: Any, pl_module: Any, checkpoint: dict[str, Any]) -> None:
        step = _counter(checkpoint.get("global_step"), "checkpoint.global_step")
        manager = self.adapter.bridge.checkpoint_manager
        if manager is None:
            return
        # Lightning runs save hooks on participating ranks while its strategy
        # chooses the actual writer. The Foreign adapter filters this to rank 0.
        self.adapter.publish_checkpoint(step=step, required=True, collective=False)
        checkpoint[_SIDECAR_MARKER] = {
            "schema_version": 1,
            "experiment": self.adapter.bridge.experiment_name,
            "step": step,
        }

    def on_load_checkpoint(self, trainer: Any, pl_module: Any, checkpoint: dict[str, Any]) -> None:
        step = _counter(checkpoint.get("global_step"), "checkpoint.global_step")
        marker = checkpoint.get(_SIDECAR_MARKER)
        if step == 0 and marker is None:
            return
        if (
            not isinstance(marker, dict)
            or marker.get("schema_version") != 1
            or marker.get("experiment") != self.adapter.bridge.experiment_name
            or type(marker.get("step")) is not int
            or marker["step"] != step
        ):
            raise ValueError("Lightning checkpoint has no matching WeTrain sidecar marker")
        self.adapter.restore_checkpoint(step=step)
        self._last_step = step

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        primary = self.adapter.bridge.goal.primary_metric
        if primary.startswith("val_") and not self._goal_validation_metric_seen:
            self.adapter.bridge.state.diagnostics["lightning_validation_metric_not_observed"] = primary
        status = "goal_reached" if (self.last_result and self.last_result.goal_reached) else None
        self.adapter.finish(status=status)

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        """Fail closed when Lightning aborts outside a WeTrain callback."""
        del trainer, pl_module
        self.adapter.observe_error(exception)
        self.adapter.finish(status="failed")

    def _bind_optimizer(self, trainer: Any) -> None:
        if self.adapter.optimizer is not None or self.adapter.learning_rate_binding is not None:
            return
        optimizers = getattr(trainer, "optimizers", None)
        if isinstance(optimizers, (list, tuple)) and optimizers:
            if all(
                isinstance(getattr(optimizer, "param_groups", None), list)
                and bool(optimizer.param_groups)
                for optimizer in optimizers
            ):
                self.adapter.optimizer = optimizers[0] if len(optimizers) == 1 else tuple(optimizers)

    def _guard_unsynchronized_lr_schedulers(self, trainer: Any) -> None:
        schedulers = getattr(trainer, "lr_scheduler_configs", None)
        if not isinstance(schedulers, (list, tuple)) or not schedulers:
            return
        if self.adapter.learning_rate_binding is not None or self.adapter._hook_for("adjust_learning_rate") is not None:
            return
        if not self.adapter.apply_learning_rate:
            return

        self.adapter.safe_actions = tuple(
            action
            for action in self.adapter.safe_actions
            if canonical_action(action) != "adjust_learning_rate"
        )
        self.adapter.bridge.state.diagnostics["lightning_lr_writeback_disabled"] = (
            "Lightning has configured LR schedulers; provide a schedule-aware LearningRateBinding "
            "or adjust_learning_rate write-back hook to enable governed LR changes"
        )

    def _metrics(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> dict[str, float]:
        if self.metric_extractor is not None:
            raw = self.metric_extractor(trainer, pl_module, outputs, batch, batch_idx)
        elif isinstance(outputs, Mapping):
            raw = outputs
        elif isinstance(outputs, (tuple, list)) and len(outputs) == 1:
            raw = {"loss": outputs[0]}
        else:
            raw = {"loss": outputs}

        metrics: dict[str, float] = {}
        for name, value in raw.items():
            scalar = _scalar(value)
            if scalar is not None:
                metrics[str(name)] = scalar
        if not metrics:
            raise ValueError(
                "Lightning outputs contain no scalar metrics; pass metric_extractor to build_lightning_callback"
            )
        return metrics

    @staticmethod
    def _validation_metrics(trainer: Any) -> dict[str, float]:
        raw = getattr(trainer, "callback_metrics", None)
        if not isinstance(raw, Mapping):
            return {}
        metrics: dict[str, float] = {}
        for name, value in raw.items():
            metric_name = str(name)
            if not metric_name.startswith("val_"):
                continue
            scalar = _scalar(value)
            if scalar is not None:
                metrics[metric_name] = scalar
        return metrics


def build_lightning_callback(
    adapter: ForeignTrainerAdapter,
    *,
    metric_extractor: MetricExtractor | None = None,
    work_unit_extractor: StepDataExtractor | None = None,
) -> Any:
    """Build an optional-dependency Lightning callback for observe, stop and recovery.

    Put this callback before ``ModelCheckpoint`` in ``Trainer(callbacks=...)`` so
    WeTrain observes the completed optimizer step before Lightning publishes a
    checkpoint for that step. By default the callback reads scalar values from
    the ``training_step`` output; use ``metric_extractor`` for custom outputs.
    It also observes aggregated ``val_*`` metrics at ``on_validation_end`` and
    skips Lightning's pre-training sanity validation. ``work_unit_extractor`` can
    declare work for each completed optimizer update using the same native event.
    """
    try:
        from pytorch_lightning.callbacks import Callback
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "pytorch-lightning is required for build_lightning_callback. "
            'Install with: pip install -e ".[lightning]"'
        ) from exc

    if adapter.capability_name == "foreign":
        adapter.capability_name = "pytorch-lightning"
    core = _LightningWeTrainCallbackCore(
        adapter=adapter,
        metric_extractor=metric_extractor,
        work_unit_extractor=work_unit_extractor,
    )

    class _LightningWeTrainCallback(Callback):  # type: ignore[misc, unused-ignore]
        def __init__(self) -> None:
            super().__init__()

        def on_train_start(self, trainer, pl_module):  # type: ignore[no-untyped-def]
            return core.on_train_start(trainer, pl_module)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):  # type: ignore[no-untyped-def]
            return core.on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

        def on_validation_end(self, trainer, pl_module):  # type: ignore[no-untyped-def]
            return core.on_validation_end(trainer, pl_module)

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):  # type: ignore[no-untyped-def]
            return core.on_save_checkpoint(trainer, pl_module, checkpoint)

        def on_load_checkpoint(self, trainer, pl_module, checkpoint):  # type: ignore[no-untyped-def]
            return core.on_load_checkpoint(trainer, pl_module, checkpoint)

        def on_train_end(self, trainer, pl_module):  # type: ignore[no-untyped-def]
            return core.on_train_end(trainer, pl_module)

        def on_exception(self, trainer, pl_module, exception):  # type: ignore[no-untyped-def]
            return core.on_exception(trainer, pl_module, exception)

        @property
        def adapter(self) -> ForeignTrainerAdapter:
            return core.adapter

        @property
        def last_result(self) -> BridgeStepResult | None:
            return core.last_result

    return _LightningWeTrainCallback()


def _counter(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Lightning {name} must be a non-negative integer")
    return value


def _native_optimizer_count(trainer: Any) -> int:
    optimizers = getattr(trainer, "optimizers", None)
    if isinstance(optimizers, (list, tuple)) and optimizers:
        return len(optimizers)
    return 1


def _scalar(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:  # noqa: BLE001
            return None
    if not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


__all__ = ["MetricExtractor", "build_lightning_callback"]
