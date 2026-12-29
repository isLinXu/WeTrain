"""Shared HuggingFace / TRL TrainerCallback adapter used by multiple frameworks.

Unsloth (SFTTrainer / UnslothTrainer), MS-Swift, LLaMA-Factory and plain
Transformers Trainer all speak the same callback protocol. This module owns
the observe + safe-LR logic; framework modules only set identity tags and
convenience builders.

Note: HF's default LR schedulers recompute ``param_groups['lr']`` from
``TrainingArguments`` / ``base_lrs`` on every ``scheduler.step()``. For WeTrain
LR write-back to stick, pass :class:`HoldLRScheduler` via
``Trainer(..., optimizers=(optimizer, hold_scheduler))`` (see
``examples/hf_trainer_wetrain_demo.py`` / ``examples/trl_sft_wetrain_demo.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.bridge import BridgeStepResult, GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from ._work_units import StepDataExtractor, try_extract_work_unit_data
from .foreign import ForeignTrainerAdapter


class HoldLRScheduler:
    """No-op scheduler so Trainer does not overwrite WeTrain LR write-backs.

    Transformers / TRL default schedulers recompute ``lr`` from
    ``TrainingArguments`` / ``base_lrs`` on every ``step()``, which fights
    control-plane mutations.
    """

    def __init__(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        self._last_lr = [float(group["lr"]) for group in optimizer.param_groups]

    def step(self, *args: Any, **kwargs: Any) -> None:
        self._last_lr = [float(group["lr"]) for group in self.optimizer.param_groups]

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def state_dict(self) -> dict[str, Any]:
        return {"_last_lr": list(self._last_lr)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._last_lr = list(state_dict.get("_last_lr", self._last_lr))


@dataclass
class HFTrainerWeTrainCallback:
    """Duck-typed TrainerCallback compatible with transformers / TRL / Swift."""

    adapter: ForeignTrainerAdapter
    framework: str = "huggingface"
    last_result: BridgeStepResult | None = field(default=None, init=False)
    log_every: int = 1
    _last_decision_step: int | None = field(default=None, init=False)
    work_unit_extractor: StepDataExtractor | None = None
    _last_work_unit_step: int | None = field(default=None, init=False)
    _last_evaluation_step: int | None = field(default=None, init=False)
    _last_evaluation_metrics: dict[str, float] | None = field(default=None, init=False)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if args is not None and self.adapter.trainer_args is None:
            self.adapter.trainer_args = args
        self._maybe_bind_optimizer(kwargs)
        native_step = getattr(state, "global_step", 0)
        if type(native_step) is not int or native_step < 0:
            raise ValueError("Hugging Face Trainer global_step must be a non-negative integer")
        if native_step > 0:
            self.adapter.restore_checkpoint(step=native_step)
            self.adapter.restore_native_controls()
        elif self.adapter.bridge.state.step != 0:
            raise RuntimeError(
                "WeTrain bridge already has progress but Hugging Face Trainer starts at step 0; "
                "restore the matching native Trainer checkpoint"
            )
        self._last_decision_step = None
        self._last_work_unit_step = None
        self._last_evaluation_step = None
        self._last_evaluation_metrics = None

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> Any:
        if args is not None and self.adapter.trainer_args is None:
            self.adapter.trainer_args = args
        self._maybe_bind_optimizer(kwargs)
        if not logs:
            return
        step = int(getattr(state, "global_step", 0) or 0)
        metrics = {
            str(k): float(v)
            for k, v in logs.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if not metrics:
            return
        if any(name.startswith("eval_") for name in metrics):
            self._report_evaluation(state, control, metrics)
            return
        if self.log_every > 1 and step % self.log_every != 0:
            return
        if "gradient_norm" not in metrics and isinstance(metrics.get("grad_norm"), (int, float)):
            metrics["gradient_norm"] = float(metrics["grad_norm"])
        lr = metrics.pop("learning_rate", None)
        # Transformers may report scheduler metadata that lags a native write
        # made at the previous callback boundary. When the optimizer or a
        # LearningRateBinding is bound, its live value is authoritative for the
        # next framework update; replaying stale log metadata would undo the
        # intervention in ForeignTrainerAdapter's observation/write-back phase.
        if self.adapter.optimizer is not None or self.adapter.learning_rate_binding is not None:
            native_lr = self.adapter.current_learning_rate()
            if native_lr is not None:
                lr = native_lr
        primary = self.adapter.bridge.goal.primary_metric
        run_agents = primary in metrics and self._last_decision_step != step
        if run_agents:
            self._last_decision_step = step
        elif self._last_decision_step == step:
            lr = self.adapter.current_learning_rate()
        epoch = getattr(state, "epoch", None)
        work_data: dict[str, Any] = {}
        work_error: str | None = None
        if self._last_work_unit_step != step:
            work_data, work_error = try_extract_work_unit_data(
                self.work_unit_extractor,
                framework=self.framework,
                step=step,
                epoch=int(epoch) if isinstance(epoch, (int, float)) else None,
                metrics=metrics,
                native_event={
                    "args": args,
                    "state": state,
                    "control": control,
                    "logs": logs or {},
                    "kwargs": kwargs,
                },
            )
        self.last_result = self.adapter.report_step(
            metrics,
            step=step,
            run_agents=run_agents,
            epoch=int(epoch) if isinstance(epoch, (int, float)) else None,
            learning_rate=float(lr) if isinstance(lr, (int, float)) else None,
            framework=self.framework,
            save_checkpoint=False,
            data=work_data,
            diagnostics=(
                {"_foreign_callback_preflight_error": work_error}
                if work_error is not None
                else None
            ),
        )
        self._last_work_unit_step = step
        return self._propagate_stop(control)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Align native progress before a scheduled native checkpoint is saved."""
        if not getattr(control, "should_save", False):
            return control
        if args is not None and self.adapter.trainer_args is None:
            self.adapter.trainer_args = args
        self._maybe_bind_optimizer(kwargs)
        native_step = getattr(state, "global_step", None)
        if type(native_step) is not int or native_step < 0:
            raise ValueError("Hugging Face Trainer global_step must be a non-negative integer")
        self._sync_native_step(native_step, state, control)
        return self._propagate_stop(control)

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Observe evaluation metrics at the completed native update boundary."""
        self._maybe_bind_optimizer(kwargs)
        scalar_metrics = {
            str(name): float(value)
            for name, value in (metrics or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if scalar_metrics:
            self._report_evaluation(state, control, scalar_metrics)
        return control

    def _report_evaluation(
        self,
        state: Any,
        control: Any,
        metrics: dict[str, float],
    ) -> Any:
        evaluation_metrics = {name: value for name, value in metrics.items() if name.startswith("eval_")}
        if not evaluation_metrics:
            return control
        step = getattr(state, "global_step", None)
        if type(step) is not int or step < 0:
            raise ValueError("Hugging Face Trainer global_step must be a non-negative integer")
        self._sync_native_step(step, state, control)

        primary = self.adapter.bridge.goal.primary_metric
        if self._last_evaluation_step == step and self._last_evaluation_metrics == evaluation_metrics:
            return control
        if primary not in evaluation_metrics:
            self.last_result = self.adapter.report_step(
                evaluation_metrics,
                step=step,
                run_agents=False,
                epoch=int(state.epoch) if isinstance(getattr(state, "epoch", None), (int, float)) else None,
                learning_rate=self.adapter.current_learning_rate(),
                diagnostics={"observation_kind": "evaluation", "hf_callback_phase": "evaluation"},
                framework=self.framework,
                save_checkpoint=False,
            )
            self._last_evaluation_step = step
            self._last_evaluation_metrics = evaluation_metrics
            return self._propagate_stop(control)
        run_agents = self._last_decision_step != step
        epoch = getattr(state, "epoch", None)
        learning_rate = self.adapter.current_learning_rate()
        self.last_result = self.adapter.report_evaluation(
            evaluation_metrics,
            step=step,
            epoch=int(epoch) if isinstance(epoch, (int, float)) else None,
            learning_rate=learning_rate,
            run_agents=run_agents,
            diagnostics={"hf_callback_phase": "evaluation"},
            framework=self.framework,
        )
        self._last_evaluation_step = step
        self._last_evaluation_metrics = evaluation_metrics
        if run_agents:
            self._last_decision_step = step
        return self._propagate_stop(control)

    def _sync_native_step(self, step: int, state: Any, control: Any) -> None:
        current_step = self.adapter.bridge.state.step
        if step < current_step:
            raise RuntimeError(
                f"Hugging Face evaluation step {step} is older than WeTrain step {current_step}"
            )
        if step == current_step:
            return
        gap = step - current_step
        epoch = getattr(state, "epoch", None)
        self.last_result = self.adapter.report_step(
            {},
            step=step,
            run_agents=False,
            epoch=int(epoch) if isinstance(epoch, (int, float)) else None,
            learning_rate=self.adapter.current_learning_rate(),
            diagnostics={"hf_callback_phase": "step_reconciliation", "native_step_gap": gap},
            framework=self.framework,
            save_checkpoint=False,
        )
        self._propagate_stop(control)

    def _propagate_stop(self, control: Any) -> Any:
        if self.last_result is None or not self.last_result.should_stop or control is None:
            return control
        for flag in ("should_training_stop", "should_epoch_stop"):
            if hasattr(control, flag):
                try:
                    setattr(control, flag, True)
                except Exception:  # noqa: BLE001
                    pass
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Publish a control-plane sidecar after HF writes its native checkpoint."""
        native_step = getattr(state, "global_step", 0)
        if type(native_step) is not int or native_step < 0:
            raise ValueError("Hugging Face Trainer global_step must be a non-negative integer")
        self.adapter.publish_checkpoint(
            step=native_step,
            required=self.adapter.bridge.checkpoint_manager is not None,
            collective=False,
        )

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        status = "goal_reached" if (self.last_result and self.last_result.goal_reached) else None
        self.adapter.finish(status=status)

    def _maybe_bind_optimizer(self, kwargs: dict[str, Any]) -> None:
        if self.adapter.optimizer is not None:
            return
        for key in ("optimizer", "optimizers"):
            value = kwargs.get(key)
            if value is None:
                continue
            if getattr(value, "param_groups", None) is not None:
                self.adapter.optimizer = value
                return
            if isinstance(value, (list, tuple)) and value and getattr(value[0], "param_groups", None) is not None:
                self.adapter.optimizer = value[0]
                return


def build_hf_trainer_callback(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any | None = None,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    apply_learning_rate: bool = True,
    log_every: int = 1,
    framework: str = "huggingface",
    work_unit_extractor: StepDataExtractor | None = None,
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
    distributed_metric_reducer_id: str | None = None,
) -> Any:
    """Build a WeTrain callback; subclass HF TrainerCallback when available."""
    adapter = ForeignTrainerAdapter(
        bridge=bridge,
        optimizer=optimizer,
        control_bindings=control_bindings or {},
        apply_learning_rate=apply_learning_rate,
        capability_name=framework,
        distributed_metric_reducer=distributed_metric_reducer,
        distributed_metric_reducer_id=distributed_metric_reducer_id,
    )
    base = HFTrainerWeTrainCallback(
        adapter=adapter,
        framework=framework,
        log_every=log_every,
        work_unit_extractor=work_unit_extractor,
    )
    try:
        from transformers import TrainerCallback
    except Exception:  # noqa: BLE001
        return base

    class _HFWeTrainCallback(TrainerCallback):  # type: ignore[misc, unused-ignore]
        def __init__(self) -> None:
            self._inner = base

        def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_train_begin(args, state, control, **kwargs)

        def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_log(args, state, control, logs=logs, **kwargs)

        def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_step_end(args, state, control, **kwargs)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_evaluate(args, state, control, metrics=metrics, **kwargs)

        def on_save(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_save(args, state, control, **kwargs)

        def on_train_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.on_train_end(args, state, control, **kwargs)

        @property
        def adapter(self) -> ForeignTrainerAdapter:
            return self._inner.adapter

        @property
        def last_result(self) -> BridgeStepResult | None:
            return self._inner.last_result

        @property
        def framework(self) -> str:
            return self._inner.framework

    return _HFWeTrainCallback()


def attach_hf_trainer_callback(trainer: Any, callback: Any) -> Any:
    """Append ``callback`` to an HF/TRL-like trainer's callback list."""
    add_callback = getattr(trainer, "add_callback", None)
    if callable(add_callback):
        add_callback(callback)
        return callback
    callbacks = getattr(trainer, "callbacks", None)
    if isinstance(callbacks, list):
        callbacks.append(callback)
        return callback
    raise TypeError(
        "Trainer does not expose add_callback() or a mutable callbacks list; "
        "pass the callback via Trainer(..., callbacks=[...]) instead."
    )
