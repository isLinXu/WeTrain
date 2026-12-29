"""Read-only native training observations for the flight recorder and policy replay.

These hooks deliberately have no control authority. Unlike a full training bridge
they do not install a step budget, agents, checkpoint hooks or an LR binding.
"""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Callable, Mapping
from importlib import import_module
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import Any

from wetrain.governance._metrics import metric_float, scalar_metrics
from wetrain.governance.flight_recorder import FlightRecorder

# Key by identity so trainer subclasses can define equality and remain unhashable.
_ACTIVE: weakref.WeakValueDictionary[int, TrainingMonitor] = weakref.WeakValueDictionary()


class TrainingMonitor:
    """Handle returned by :func:`attach`. Only the latest scalar observation is retained."""

    def __init__(self, framework: str, log_path: Path | None) -> None:
        self.framework = framework
        self.log_path = log_path
        self.steps = 0
        self.observations = 0
        self.last_logged_step: int | None = None
        self.non_finite_steps = 0
        self._metrics: dict[str, float] = {}
        self._target: weakref.ReferenceType[Any] | None = None
        self._depth = 0
        self.recording_error: str | None = None
        self._recorder = FlightRecorder(log_path) if log_path is not None else None
        if log_path is not None:
            # Surface permission or directory errors before the first native update.
            with log_path.open("a", encoding="utf-8"):
                pass
        self._remove: Callable[[], None] | None = None

    @property
    def last_metrics(self) -> dict[str, float]:
        """Latest training metrics, independent of later evaluation or summary logs."""
        return self._metrics.copy()

    def summary(self) -> dict[str, Any]:
        """Return the native step, sample count and last observed training values."""
        return {
            "framework": self.framework,
            "steps": self.steps,
            "observations": self.observations,
            "last_logged_step": self.last_logged_step,
            "non_finite_steps": self.non_finite_steps,
            "last_metrics": self.last_metrics,
            "recording_error": self.recording_error,
        }

    def detach(self) -> None:
        """Remove only this observer. Repeated calls are safe."""
        if self._remove is not None:
            self._remove()
            self._remove = None

    def __enter__(self) -> TrainingMonitor:
        self._depth += 1
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._depth -= 1
        if self._depth == 0:
            self.detach()

    def _observe(self, step: int, metrics: dict[str, float], optimizer: Any, *, writer: bool) -> None:
        if step <= 0 or step == self.last_logged_step:
            return
        self.steps = step
        self.last_logged_step = step
        self.observations += 1
        groups = getattr(optimizer, "param_groups", None)
        if groups and "learning_rate" not in metrics:
            lr = metric_float(groups[0].get("lr"))
            if lr is not None:
                metrics["learning_rate"] = lr
        self._metrics = metrics
        if any(not isfinite(value) for value in metrics.values()):
            self.non_finite_steps += 1
        if writer and self._recorder is not None:
            try:
                if not self._recorder.records_written and self._recorder.path.stat().st_size:
                    raise FileExistsError(f"Another writer has used {self._recorder.path}")
                self._recorder.record(
                    step=step,
                    metrics=metrics,
                    learning_rate=metrics.get("learning_rate", 0.0),
                    tags={"framework": self.framework, "observation": "post_step"},
                )
            except OSError as exc:
                # Never signal a failed optimizer step after it has already run.
                self._recorder = None
                self.recording_error = str(exc)
                warnings.warn(f"WeTrain stopped recording this run: {exc}", RuntimeWarning, stacklevel=2)


def _native_gradient_norm(parameters: list[Any]) -> float:
    """Use a grouped reduction when possible, with stable overflow and sparse handling."""
    import torch

    total_norm = getattr(torch.nn.utils, "get_total_norm", None)
    if total_norm is not None and all(p.grad.layout == torch.strided for p in parameters):
        norm = float(total_norm([p.grad.detach() for p in parameters]).item())
        if isfinite(norm):
            return norm
    # A finite fp16 gradient can have a norm above the fp16 range.
    from wetrain.torch.torch_utils import _gradient_norm

    return _gradient_norm(parameters)


def _attach_optimizer(optimizer: Any, monitor: TrainingMonitor) -> Callable[[], None]:
    import torch

    if not isinstance(optimizer, torch.optim.Optimizer) or not hasattr(optimizer, "register_step_post_hook"):
        raise TypeError("Pass a PyTorch optimizer with register_step_post_hook (PyTorch 2.0+).")

    def after_step(opt: Any, args: Any, kwargs: Any) -> None:
        parameters = [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
        metrics = {}
        if parameters:
            metrics["grad_norm"] = _native_gradient_norm(parameters)
        dist = torch.distributed
        writer = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        monitor._observe(monitor.steps + 1, metrics, opt, writer=writer)

    handle = optimizer.register_step_post_hook(after_step)
    return handle.remove


def _attach_trainer(trainer: Any, monitor: TrainingMonitor) -> Callable[[], None]:
    base = import_module("transformers").TrainerCallback

    class Observer(base):  # type: ignore[valid-type, misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            monitor.steps = int(state.global_step)

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            monitor.steps = int(state.global_step)

        def on_log(
            self, args: Any, state: Any, control: Any, logs: Mapping[str, Any] | None = None, **kwargs: Any
        ) -> None:
            if not logs or "train_runtime" in logs or any(k.startswith(("eval_", "test_")) for k in logs):
                return
            if monitor.framework == "trl":
                from .trl import normalize_trl_metrics

                metrics = normalize_trl_metrics(logs, drop_non_finite=False)
            else:
                metrics = scalar_metrics(logs)
            if metrics:
                monitor._observe(
                    int(state.global_step),
                    metrics,
                    kwargs.get("optimizer"),
                    writer=getattr(state, "is_world_process_zero", True),
                )

    callback = Observer()
    trainer.add_callback(callback)

    def remove() -> None:
        if callback in trainer.callback_handler.callbacks:
            trainer.remove_callback(callback)

    return remove


def _attach_lightning(trainer: Any, monitor: TrainingMonitor, namespace: str) -> Callable[[], None]:
    base = import_module(namespace).Callback

    class Observer(base):  # type: ignore[valid-type, misc]
        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            monitor.steps = int(trainer.global_step)

        def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
            step = int(trainer.global_step)
            if step == monitor.steps:  # gradient accumulation, no optimizer update
                return
            metrics = scalar_metrics(outputs if isinstance(outputs, Mapping) else {"loss": outputs})
            loss = metric_float(trainer.callback_metrics.get("loss"))
            if loss is not None:
                metrics["loss"] = loss
            opt = trainer.optimizers[0] if trainer.optimizers else None
            monitor._observe(step, metrics, opt, writer=trainer.is_global_zero)

    callback = Observer()
    trainer.callbacks.append(callback)

    def remove() -> None:
        if callback in trainer.callbacks:
            trainer.callbacks.remove(callback)

    return remove


def _identify_target(target: Any) -> tuple[str, set[str]]:
    # Walk the MRO so user subclasses and TRL's Trainer subclasses keep their identity.
    modules = {cls.__module__.split(".")[0] for cls in type(target).__mro__}
    if "torch" in modules and hasattr(target, "param_groups"):
        framework = "pytorch"
    elif modules.intersection({"pytorch_lightning", "lightning"}) and hasattr(target, "fit"):
        framework = "lightning"
    elif modules.intersection({"transformers", "trl"}) and callable(getattr(target, "add_callback", None)):
        framework = "trl" if "trl" in modules else "huggingface"
    else:
        raise TypeError("Pass a PyTorch optimizer, Hugging Face Trainer, TRL trainer or Lightning Trainer.")
    return framework, modules


def attach(target: Any, *, log_path: str | Path | None = None) -> TrainingMonitor:
    """Observe an existing PyTorch optimizer, HF/TRL Trainer or Lightning Trainer.

    Attach before training. Native training and checkpoint policies are untouched.
    Set log_path to a fresh file to record observations for offline replay.
    Use monitor.detach() or a with block to release the hook.
    """
    path = Path(log_path).expanduser().resolve() if log_path is not None else None

    framework, modules = _identify_target(target)
    key = id(target)
    current = _ACTIVE.get(key)
    if current is not None and current._target is not None and current._target() is target:
        if current.log_path != path:
            raise ValueError("Already attached with a different log_path. Call detach() first.")
        return current
    if path is not None and path.suffix.lower() == ".csv":
        raise ValueError("The monitor writes JSONL. Choose a log_path such as run.wtflight.jsonl.")
    if path is not None and path.exists() and (not path.is_file() or path.stat().st_size):
        raise FileExistsError(f"Choose a fresh log_path to avoid mixing runs: {path}")
    if path is not None and any(m.log_path == path for m in _ACTIVE.values()):
        raise FileExistsError(f"Choose a fresh log_path. Another monitor is using {path}")
    monitor = TrainingMonitor(framework, path)
    monitor._target = weakref.ref(target)
    if framework == "pytorch":
        unregister = _attach_optimizer(target, monitor)
    elif framework == "lightning":
        namespace = "pytorch_lightning" if "pytorch_lightning" in modules else "lightning.pytorch"
        unregister = _attach_lightning(target, monitor, namespace)
    else:
        unregister = _attach_trainer(target, monitor)

    def remove() -> None:
        unregister()
        if _ACTIVE.get(key) is monitor:
            _ACTIVE.pop(key)

    monitor._remove = remove
    _ACTIVE[key] = monitor
    return monitor
