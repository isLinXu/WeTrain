"""Opt-in safety at a single native optimizer boundary. No trainer loop ownership."""

from __future__ import annotations

import math
import weakref
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from importlib import import_module
from types import MethodType, TracebackType
from typing import Any

from wetrain.governance.policy import InterventionPolicy
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy

from ._optimizer_protection import OptimizerMutationProvider, OptimizerSnapshot
from .monitor import _identify_target, _native_gradient_norm

_ACTIVE: weakref.WeakValueDictionary[int, TrainingGuard] = weakref.WeakValueDictionary()


class _Veto(Exception):
    """Abort the native optimizer before it writes. Caught inside the same call."""


def _check_process() -> None:
    import torch

    dist = torch.distributed
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        raise RuntimeError("protect requires single-process training. Distributed vetoes need rank consensus.")


class TrainingGuard:
    """Handle returned by protect(). Counters refer to optimizer attempts, not minibatches."""

    def __init__(
        self,
        framework: str,
        *,
        max_grad_norm: float | None,
        lr_factor: float,
        recovery_steps: int,
        rollback: bool,
        policy: InterventionPolicy,
    ) -> None:
        self.framework = framework
        self.attempts = self.committed = self.skipped = self.restored = 0
        self.last_committed = False
        self._events: deque[dict[str, Any]] = deque(maxlen=100)
        self._gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=max_grad_norm))
        self._factor = lr_factor
        self._window = recovery_steps
        self._remaining = 0
        self._rollback = rollback
        self._policy = policy
        self._unbind: Callable[[], None] | None = None
        self._remove: Callable[[], None] | None = None
        self._depth = 0

    @property
    def history(self) -> list[dict[str, Any]]:
        """Last 100 outcomes. A non-finite gradient norm is represented by None."""
        return [event.copy() for event in self._events]

    def summary(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "attempts": self.attempts,
            "committed": self.committed,
            "skipped": self.skipped,
            "restored": self.restored,
            "history": self.history,
        }

    def detach(self) -> None:
        """Remove this guard's bindings, leaving the native trainer and other hooks intact."""
        self._release()
        if self._remove is not None:
            self._remove()
            self._remove = None

    def __enter__(self) -> TrainingGuard:
        if self._remove is None:
            raise RuntimeError("Guard already detached")
        self._depth += 1
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._depth -= 1
        if not self._depth:
            self.detach()

    def _release(self) -> None:
        if self._unbind is not None:
            self._unbind()
            self._unbind = None

    def _bind(self, optimizer: Any) -> None:
        import torch

        _check_process()
        if type(optimizer).__module__.startswith("accelerate."):
            if getattr(optimizer, "scaler", None) is not None:
                raise RuntimeError("protect does not support GradScaler")
            optimizer = optimizer.optimizer
        if type(optimizer) not in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW):
            raise TypeError("protect requires a native torch.optim.SGD, Adam or AdamW optimizer")
        if not hasattr(optimizer, "register_step_pre_hook"):
            raise TypeError("protect requires PyTorch 2.0+ with register_step_pre_hook")
        if any(g.get("differentiable") or g.get("capturable") for g in optimizer.param_groups):
            raise ValueError("protect requires eager, non-differentiable optimizer steps")
        key = id(optimizer)
        if self._unbind is not None or key in _ACTIVE:
            raise ValueError("Optimizer already protected. Call detach() first.")
        provider = OptimizerMutationProvider(optimizer, self._policy)
        original = optimizer.step
        previous = vars(optimizer).get("step")
        active = True
        running = False

        # A previously cached bound method would bypass the reversible wrapper
        # and its veto handler. Refuse that call before any native writes.
        def check_binding(opt: Any, inputs: Any, options: Any) -> None:
            if not running:
                raise RuntimeError("Use optimizer.step() directly while protected, not a cached step method")

        binding = optimizer.register_step_pre_hook(check_binding)

        @wraps(original)
        def guarded(opt: Any, *args: Any, **kwargs: Any) -> Any:
            # A scheduler created later may retain this function even after detach.
            nonlocal running
            if not active:
                return original(*args, **kwargs)
            if running:
                raise RuntimeError("protect does not support reentrant optimizer steps")
            running = True
            try:
                return self._step(provider, original, args, kwargs)
            finally:
                running = False

        def release() -> None:
            nonlocal active
            active = False
            binding.remove()
            if getattr(optimizer.step, "__func__", None) is guarded:
                if previous is None:
                    del optimizer.step
                else:
                    optimizer.step = previous
            _ACTIVE.pop(key, None)

        optimizer.step = MethodType(guarded, optimizer)
        self._unbind = release
        _ACTIVE[key] = self

    def _step(
        self,
        provider: OptimizerMutationProvider,
        native: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        _check_process()
        optimizer = provider.optimizer
        if getattr(optimizer, "found_inf", None) is not None:
            raise RuntimeError("protect does not support GradScaler")
        self.last_committed = False
        snapshot = None
        loss = None
        event: dict[str, Any] = {}

        def check() -> None:
            nonlocal snapshot
            params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            norm = _native_gradient_norm(params) if params else 0.0
            self.attempts += 1
            decision = self._gate.evaluate(step=self.attempts, metrics={"grad_norm": norm})
            event.update(
                step=self.attempts,
                grad_norm=norm if math.isfinite(norm) else None,
                reason=decision.reason,
                lr_scale=1.0,
                learning_rate=None,
            )
            if not params or not decision.commit:
                if not params:
                    event["reason"] = "no gradients"
                raise _Veto
            if self._rollback:
                snapshot = OptimizerSnapshot(optimizer)
            progress = (self._window - self._remaining) / self._window
            factor = self._factor + (1.0 - self._factor) * progress
            scale, rate, reason = stack.enter_context(provider.scaled(self.attempts, factor))
            event.update(lr_scale=scale, learning_rate=rate, lr_reason=reason)

        def before(opt: Any, inputs: tuple[Any, ...], options: dict[str, Any]) -> Any:
            # The last native pre-hook sees earlier gradient transforms. Lightning
            # computes gradients inside the closure, so check after it returns.
            closure = inputs[1] if len(inputs) > 1 else options.get("closure")
            if closure is None:
                check()
                return None

            def checked_closure() -> Any:
                nonlocal loss
                loss = closure()
                check()
                return loss

            if len(inputs) > 1:
                return (inputs[0], checked_closure, *inputs[2:]), options
            return inputs, {**options, "closure": checked_closure}

        try:
            with ExitStack() as stack:
                stack.callback(optimizer.register_step_pre_hook(before).remove)
                result = native(*args, **kwargs)
            if snapshot is not None and not snapshot.valid(optimizer):
                snapshot.restore()
                self._finish(event, "restored", "non-finite parameters or optimizer state")
                return result
        except _Veto:
            optimizer.zero_grad(set_to_none=True)
            self._finish(event, "skipped", event["reason"])
            return loss
        except BaseException:
            if snapshot is not None:
                snapshot.restore()
                self._finish(event, "restored", "optimizer error")
            elif event:
                self._finish(event, "failed", "optimizer error")
            raise
        self._finish(event, "committed", event["reason"])
        return result

    def _finish(self, event: dict[str, Any], status: str, reason: str) -> None:
        self.last_committed = status == "committed"
        if self.last_committed:
            self.committed += 1
            self._remaining = max(0, self._remaining - 1)
        else:
            if reason != "no gradients":
                self._remaining = self._window
            self.skipped += int(status == "skipped")
            self.restored += int(status == "restored")
        self._events.append({**event, "status": status, "reason": reason})


def _trainer_callback(trainer: Any, guard: TrainingGuard) -> Callable[[], None]:
    base = import_module("transformers").TrainerCallback

    class Protection(base):  # type: ignore[valid-type, misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if (
                args.world_size != 1
                or args.fp16
                or args.bf16
                or getattr(trainer, "is_deepspeed_enabled", False)
                or getattr(trainer, "is_fsdp_enabled", False)
            ):
                raise RuntimeError("protect requires single-process full-precision Trainer training")
            guard._bind(kwargs.get("optimizer"))

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            guard._release()

    callback = Protection()
    trainer.add_callback(callback)

    def remove() -> None:
        if callback in trainer.callback_handler.callbacks:
            trainer.remove_callback(callback)

    return remove


def _lightning_callback(trainer: Any, guard: TrainingGuard, namespace: str) -> Callable[[], None]:
    base = import_module(namespace).Callback

    class Protection(base):  # type: ignore[valid-type, misc]
        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            if (
                trainer.world_size != 1
                or len(trainer.optimizers) != 1
                or not pl_module.automatic_optimization
                or str(trainer.precision) not in ("32", "32-true", "64", "64-true")
            ):
                raise RuntimeError(
                    "protect requires single-process full-precision Lightning with one automatic optimizer"
                )
            guard._bind(trainer.optimizers[0])

        def on_train_end(self, trainer: Any, pl_module: Any) -> None:
            guard._release()

        def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
            guard._release()

    callback = Protection()
    trainer.callbacks.append(callback)

    def remove() -> None:
        if callback in trainer.callbacks:
            trainer.callbacks.remove(callback)

    return remove


def protect(
    target: Any,
    *,
    max_grad_norm: float | None = None,
    lr_factor: float = 1.0,
    recovery_steps: int = 2,
    rollback: bool = False,
    policy: InterventionPolicy | None = None,
) -> TrainingGuard:
    """Veto non-finite or oversized gradients before an SGD/Adam/AdamW update.

    Pass a native optimizer, HF/TRL trainer or Lightning Trainer before training.
    Optionally scale each group's scheduled LR for the next recovery_steps valid
    updates, or snapshot parameters and optimizer state to undo non-finite writes.
    The trainer's global step, scheduler, buffers and RNG remain host-owned.
    """
    if max_grad_norm is not None and (
        isinstance(max_grad_norm, bool) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")
    if isinstance(lr_factor, bool) or not 0 < lr_factor <= 1:
        raise ValueError("lr_factor must be in (0, 1]")
    if type(recovery_steps) is not int or recovery_steps < 1:
        raise ValueError("recovery_steps must be a positive integer")
    if policy is not None and not isinstance(policy, InterventionPolicy):
        raise TypeError("policy must be an InterventionPolicy")
    if not isinstance(rollback, bool):
        raise TypeError("rollback must be a bool")
    framework, modules = _identify_target(target)
    key = id(target)
    if key in _ACTIVE:
        raise ValueError("Already protected. Call detach() first.")
    guard = TrainingGuard(
        framework,
        max_grad_norm=max_grad_norm,
        lr_factor=lr_factor,
        recovery_steps=recovery_steps,
        rollback=rollback,
        policy=policy or InterventionPolicy.learning_rate(min_lr=0, max_relative_change=1),
    )
    unregister = None
    if framework == "pytorch":
        guard._bind(target)
    elif framework == "lightning":
        namespace = "pytorch_lightning" if "pytorch_lightning" in modules else "lightning.pytorch"
        unregister = _lightning_callback(target, guard, namespace)
    else:
        unregister = _trainer_callback(target, guard)

    def remove() -> None:
        if unregister is not None:
            unregister()
        _ACTIVE.pop(key, None)

    guard._remove = remove
    _ACTIVE[key] = guard
    return guard
