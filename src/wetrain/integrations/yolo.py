"""Ultralytics YOLO-style callback adapter (optional dependency)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from ..core.bridge import BridgeStepResult, GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from ._work_units import StepDataExtractor, try_extract_work_unit_data
from .foreign import ForeignTrainerAdapter


@dataclass
class YOLOWeTrainCallbacks:
    """Callback object compatible with Ultralytics ``add_callback`` hooks.

    Register with::

        callbacks = YOLOWeTrainCallbacks(adapter)
        attach_yolo_callbacks(model, callbacks)

    Only observation + LR sync are performed. YOLO keeps ownership of the
    training step, EMA, and native checkpoints.
    """

    adapter: ForeignTrainerAdapter
    work_unit_extractor: StepDataExtractor | None = None
    last_result: BridgeStepResult | None = field(default=None, init=False)
    _step: int = field(default=0, init=False)
    _last_epoch: int | None = field(default=None, init=False)
    _training_epoch_active: bool = field(default=False, init=False)
    _native_trainer: Any | None = field(default=None, init=False, repr=False)
    _saved_checkpoint_epoch: int | None = field(default=None, init=False, repr=False)
    _published_checkpoint_epoch: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Ultralytics' LambdaLR would otherwise overwrite optimizer-only LR writes
        # at the next epoch boundary. Keep its next scheduled value aligned too.
        self.adapter.add_writeback_hook("adjust_learning_rate", self._sync_scheduler_lr)

    def on_train_epoch_start(self, _trainer: Any) -> None:
        """Track native training epochs so Ultralytics final evaluation is ignored."""
        self._training_epoch_active = True

    def on_train_epoch_end(self, trainer: Any) -> None:
        self._maybe_bind_optimizer(trainer)
        self._report_from_trainer(trainer, boundary="epoch")
        self._training_epoch_active = False

    def on_fit_epoch_end(self, trainer: Any) -> None:
        # Ultralytics also emits this hook from final_eval(), outside any training epoch.
        # Do not turn that best-checkpoint evaluation into a new control step.
        epoch = int(getattr(trainer, "epoch", 0) or 0)
        if not self._training_epoch_active and epoch != self._last_epoch:
            return
        self._maybe_bind_optimizer(trainer)
        self._report_from_trainer(trainer, boundary="fit")
        self._training_epoch_active = False

    def on_train_batch_end(self, trainer: Any) -> None:
        """Reapply an existing stop decision without treating a batch as a control step.

        Ultralytics calls this hook for every batch, including gradient-accumulation
        batches where no optimizer update occurred. The default training loop does
        not emit its reserved ``optimizer_step`` callback, so this hook cannot safely
        drive WeTrain observations or interventions.
        """
        self._propagate_stop(trainer)

    def on_train_start(self, trainer: Any) -> None:
        self._maybe_bind_optimizer(trainer)
        start_epoch = getattr(trainer, "start_epoch", 0)
        if type(start_epoch) is not int or start_epoch < 0:
            raise ValueError("Ultralytics start_epoch must be a non-negative integer")
        if start_epoch > 0:
            self.adapter.restore_checkpoint(step=start_epoch)
            self.adapter.restore_native_controls()
            self._step = start_epoch
            self._last_epoch = start_epoch - 1
            self._published_checkpoint_epoch = start_epoch - 1

    def on_model_save(self, trainer: Any) -> None:
        """Pair a completed native epoch checkpoint with the post-validation sidecar."""
        self._saved_checkpoint_epoch = int(getattr(trainer, "epoch", 0) or 0)
        self._publish_checkpoint_if_ready(trainer, self._saved_checkpoint_epoch)

    def on_train_end(self, trainer: Any) -> None:
        status = "goal_reached" if (self.last_result and self.last_result.goal_reached) else None
        self.adapter.finish(status=status)

    def _maybe_bind_optimizer(self, trainer: Any) -> None:
        """Auto-attach trainer.optimizer so AdaptiveLR can write LR back."""
        self._native_trainer = trainer
        if self.adapter.optimizer is not None:
            return
        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is not None and getattr(optimizer, "param_groups", None) is not None:
            self.adapter.optimizer = optimizer

    def _sync_scheduler_lr(self, _target_lr: Any) -> None:
        """Make the next scheduled native LR equal the governed optimizer LR."""
        trainer = self._native_trainer
        scheduler = getattr(trainer, "scheduler", None)
        if scheduler is None:
            return
        optimizer = getattr(trainer, "optimizer", None)
        groups = getattr(optimizer, "param_groups", None)
        base_lrs = getattr(scheduler, "base_lrs", None)
        lr_lambdas = getattr(scheduler, "lr_lambdas", None)
        if (
            not isinstance(groups, list)
            or not isinstance(base_lrs, list)
            or not isinstance(lr_lambdas, list)
            or len(groups) != len(base_lrs)
            or len(groups) != len(lr_lambdas)
        ):
            raise RuntimeError("Ultralytics LR scheduler does not expose compatible base_lrs and lr_lambdas")

        next_epoch = int(getattr(scheduler, "last_epoch", -1)) + 1
        adjusted_base_lrs: list[float] = []
        for group, lr_lambda in zip(groups, lr_lambdas, strict=True):
            if not callable(lr_lambda):
                raise RuntimeError("Ultralytics LR scheduler has a non-callable LR schedule")
            scale = float(lr_lambda(next_epoch))
            group_lr = float(group["lr"])
            if not isfinite(scale) or scale <= 0 or not isfinite(group_lr) or group_lr < 0:
                raise ValueError("Cannot preserve the requested LR through the next scheduler step")
            adjusted_base_lrs.append(group_lr / scale)

        previous = list(base_lrs)
        try:
            base_lrs[:] = adjusted_base_lrs
        except Exception:
            base_lrs[:] = previous
            raise

    def _report_from_trainer(self, trainer: Any, *, boundary: str) -> None:
        metrics = _trainer_metrics(trainer)
        if not metrics:
            return
        epoch = int(getattr(trainer, "epoch", 0) or 0)
        fresh = epoch != self._last_epoch
        if fresh:
            self._step = max(self._step + 1, epoch + 1)
            self._last_epoch = epoch
        lr = _trainer_lr(trainer)
        diagnostics = {"boundary": boundary}
        if boundary == "fit" and self._is_validation_goal(metrics):
            diagnostics["observation_kind"] = "evaluation"
        work_data: dict[str, Any] = {}
        work_error: str | None = None
        if fresh:
            work_data, work_error = try_extract_work_unit_data(
                self.work_unit_extractor,
                framework="ultralytics_yolo",
                step=self._step,
                epoch=epoch,
                metrics=metrics,
                native_event={"trainer": trainer, "boundary": boundary},
            )
        if work_error is not None:
            diagnostics["_foreign_callback_preflight_error"] = work_error
        self.last_result = self.adapter.report_step(
            metrics,
            step=self._step,
            epoch=epoch,
            learning_rate=lr,
            run_agents=fresh,
            # Publish only when the matching native model checkpoint exists.
            save_checkpoint=False,
            framework="ultralytics_yolo",
            data=work_data,
            diagnostics=diagnostics,
        )
        self._propagate_stop(trainer)
        self._publish_checkpoint_if_ready(trainer, epoch)

    def _is_validation_goal(self, metrics: Mapping[str, float]) -> bool:
        primary = self.adapter.bridge.goal.primary_metric
        if primary in {"map50", "map50_95", "precision", "recall", "fitness"}:
            return primary in metrics
        if primary in {"box_loss", "cls_loss"}:
            return f"val/{primary}" in metrics and f"train/{primary}" not in metrics
        return primary.startswith(("val_", "val/", "eval_", "metrics/")) and primary in metrics

    def _publish_checkpoint_if_ready(self, trainer: Any, epoch: int) -> None:
        if (
            self._saved_checkpoint_epoch != epoch
            or self._published_checkpoint_epoch == epoch
            or self.adapter.bridge.state.step != epoch + 1
        ):
            return
        self.adapter.publish_checkpoint(
            step=epoch + 1,
            required=self.adapter.bridge.checkpoint_manager is not None,
            collective=False,
        )
        self._published_checkpoint_epoch = epoch

    def _propagate_stop(self, trainer: Any) -> None:
        if self.last_result is not None and self.last_result.should_stop:
            # Best-effort early stop signal for trainers that honour the flag.
            if hasattr(trainer, "stop_training"):
                try:
                    trainer.stop_training = True
                except Exception:  # noqa: BLE001
                    pass
            stop = getattr(trainer, "stop", None)
            if isinstance(stop, bool) or stop is None:
                try:
                    trainer.stop = True
                except Exception:  # noqa: BLE001
                    pass


def attach_yolo_callbacks(
    model: Any, callbacks: YOLOWeTrainCallbacks, *, epoch_boundary: str = "fit",
) -> YOLOWeTrainCallbacks:
    """Attach WeTrain callbacks to an Ultralytics-like model if supported."""
    add_callback = getattr(model, "add_callback", None)
    if not callable(add_callback):
        raise TypeError(
            "YOLO model does not expose add_callback(); pass an Ultralytics YOLO model "
            "or register YOLOWeTrainCallbacks methods manually."
        )
    if epoch_boundary not in {"fit", "train"}:
        raise ValueError("epoch_boundary must be 'fit' or 'train'")
    # Decide after validation by default; register one epoch boundary only.
    if epoch_boundary == "fit":
        add_callback("on_fit_epoch_end", callbacks.on_fit_epoch_end)
    else:
        add_callback("on_train_epoch_end", callbacks.on_train_epoch_end)
    add_callback("on_train_epoch_start", callbacks.on_train_epoch_start)
    add_callback("on_train_start", callbacks.on_train_start)
    add_callback("on_model_save", callbacks.on_model_save)
    add_callback("on_train_end", callbacks.on_train_end)
    return callbacks


def build_yolo_adapter(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> YOLOWeTrainCallbacks:
    adapter = ForeignTrainerAdapter(
        bridge=bridge,
        optimizer=optimizer,
        control_bindings=control_bindings or {},
        apply_learning_rate=apply_learning_rate,
        capability_name="ultralytics-yolo",
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )
    return YOLOWeTrainCallbacks(adapter=adapter, work_unit_extractor=work_unit_extractor)


def _trainer_loss(trainer: Any) -> float | None:
    for attr in ("loss", "tloss", "loss_items"):
        value = getattr(trainer, attr, None)
        if isinstance(value, (int, float)):
            return float(value)
        # torch tensor
        item = getattr(value, "item", None)
        if callable(item):
            try:
                return float(item())
            except Exception:  # noqa: BLE001
                continue
    metrics = getattr(trainer, "metrics", None)
    if isinstance(metrics, dict):
        for key in ("loss", "train/loss", "box_loss"):
            if key in metrics and isinstance(metrics[key], (int, float)):
                return float(metrics[key])
    return None


def _trainer_lr(trainer: Any) -> float | None:
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is not None:
        groups = getattr(optimizer, "param_groups", None)
        if isinstance(groups, list) and groups and isinstance(groups[0].get("lr"), (int, float)):
            return float(groups[0]["lr"])
    lf = getattr(trainer, "lf", None)
    if isinstance(lf, (int, float)):
        return float(lf)
    return None


def _trainer_metrics(trainer: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    raw = getattr(trainer, "metrics", None)
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, (int, float)):
                metrics[str(key)] = float(value)
    loss = _trainer_loss(trainer)
    if loss is not None:
        metrics.setdefault("loss", loss)
    return normalize_yolo_metrics(metrics)


def normalize_yolo_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Copy numeric YOLO metrics and add stable aliases for WeTrain goals."""
    out: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            out[str(key)] = float(value)
    alias_map = {
        "map50": ("metrics/mAP50(B)", "metrics/mAP50", "mAP50"),
        "map50_95": ("metrics/mAP50-95(B)", "metrics/mAP50-95", "mAP50-95"),
        "precision": ("metrics/precision(B)", "precision"),
        "recall": ("metrics/recall(B)", "recall"),
        "box_loss": ("train/box_loss", "val/box_loss", "box_loss"),
        "cls_loss": ("train/cls_loss", "val/cls_loss", "cls_loss"),
    }
    for alias, keys in alias_map.items():
        if alias in out:
            continue
        for key in keys:
            if key in out:
                out[alias] = out[key]
                break
    return out


def select_yolo_objective(
    metrics: Mapping[str, Any],
    *,
    results: Any | None = None,
    objective: str = "map50",
) -> float | None:
    """Pick a scalar objective from bridge metrics and/or Ultralytics results.

    ``objective``:
    - ``map50`` / ``map50_95`` / ``fitness`` → higher is better
    - ``loss`` / ``box_loss`` → lower is better
    """
    normalized = normalize_yolo_metrics(metrics)
    results_dict = getattr(results, "results_dict", None) if results is not None else None
    if isinstance(results_dict, Mapping):
        normalized = normalize_yolo_metrics({**normalize_yolo_metrics(results_dict), **normalized})

    key = objective.strip().lower().replace("-", "_")
    if key in {"map50", "map", "map_50"}:
        for candidate in ("map50", "metrics/mAP50(B)", "metrics/mAP50"):
            if candidate in normalized:
                return float(normalized[candidate])
    if key in {"map50_95", "map5095", "map50-95"}:
        for candidate in ("map50_95", "metrics/mAP50-95(B)", "metrics/mAP50-95"):
            if candidate in normalized:
                return float(normalized[candidate])
    if key == "fitness":
        fitness = getattr(results, "fitness", None)
        if isinstance(fitness, (int, float)):
            return float(fitness)
        if "fitness" in normalized:
            return float(normalized["fitness"])
    if key in {"loss", "box_loss"}:
        for candidate in (key, "loss", "box_loss", "train/box_loss", "val/box_loss"):
            if candidate in normalized:
                return float(normalized[candidate])
    return None


def objective_direction(objective: str) -> str:
    """Return ``max`` or ``min`` for a YOLO objective name."""
    key = objective.strip().lower().replace("-", "_")
    if key in {"loss", "box_loss", "cls_loss", "dfl_loss"}:
        return "min"
    return "max"
