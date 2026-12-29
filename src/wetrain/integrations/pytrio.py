"""Thin control-plane adapter for PyTRIO remote LLM post-training loops.

PyTRIO (Tinker-style SDK) executes heavy forward/backward passes, optimizer
updates, sampling, and remote state persistence on a remote GPU cluster while
leaving the step loop and per-step ``AdamParams`` construction in local Python.

WeTrain intentionally keeps this adapter thin:
- No optional ``pytrio`` package is imported when importing this module.
- PyTRIO still owns remote execution (``forward_backward``, ``optim_step``,
  ``sample``, ``save_state``, ``load_state``) and data batching.
- WeTrain observes step metrics, runs governed agents, syncs safe LR changes
  into the live ``AdamParams`` container, respects ``should_stop``, and pairs
  remote ``save_state`` paths with local WeTrain control-plane sidecars.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from math import isfinite
from typing import Any

from ..core.bridge import BridgeStepResult, GenericTrainingBridge
from ..governance.capabilities import (
    DataWeightsBinding,
    LearningRateBinding,
    NativeActionBinding,
    NativeControlBinding,
)
from ..governance.pre_commit_gate import PreCommitDecision, PreCommitGate
from .foreign import ForeignTrainerAdapter


@dataclass(slots=True)
class PyTRIOAdamParams:
    """Typed mirror of ``pytrio.AdamParams`` for governed per-step updates."""

    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0

    def __post_init__(self) -> None:
        lr = float(self.learning_rate)
        if not isfinite(lr) or lr <= 0.0:
            raise ValueError(f"PyTRIOAdamParams.learning_rate must be finite and > 0, got {self.learning_rate!r}")
        self.learning_rate = lr
        self.beta1 = float(self.beta1)
        self.beta2 = float(self.beta2)
        self.eps = float(self.eps)
        self.weight_decay = float(self.weight_decay)
        self.grad_clip_norm = float(self.grad_clip_norm)

    def to_dict(self) -> dict[str, float]:
        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
        }

    def to_pytrio(self, adam_params_cls: type[Any] | None = None) -> Any:
        """Convert to a native ``pytrio.AdamParams`` instance if available.

        If ``adam_params_cls`` is provided it is instantiated directly;
        otherwise ``pytrio.AdamParams`` is imported lazily when installed.
        Falls back to a copy of :class:`PyTRIOAdamParams` when ``pytrio`` is
        not installed (e.g. simulated/offline tests).
        """
        cls = adam_params_cls
        if cls is None:
            try:
                pytrio_mod = import_module("pytrio")
                cls = getattr(pytrio_mod, "AdamParams", None)
            except ImportError:
                cls = None
        if cls is None:
            return replace(self)
        return cls(**self.to_dict())


def _resolve_future(value: Any) -> Any:
    result_fn = getattr(value, "result", None)
    if callable(result_fn):
        return result_fn()
    return value


async def _resolve_awaitable(value: Any) -> Any:
    """Resolve PyTRIO async calls (handles both single-await and double-await APIFuture)."""
    import inspect

    current = value
    for _ in range(3):
        if inspect.isawaitable(current):
            current = await current
        else:
            break
    return _resolve_future(current)


def _extract_numeric_mapping(
    source: Any,
    *,
    prefix: str = "",
    drop_non_finite: bool = True,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if source is None:
        return out
    items: Iterable[tuple[Any, Any]]
    if isinstance(source, Mapping):
        nested = source.get("metrics")
        if isinstance(nested, Mapping):
            out.update(_extract_numeric_mapping(nested, prefix=prefix, drop_non_finite=drop_non_finite))
        items = source.items()
    else:
        metrics_attr = getattr(source, "metrics", None)
        if isinstance(metrics_attr, Mapping):
            items = metrics_attr.items()
        else:
            items = ()
        for attr_name in ("loss", "grad_norm", "kl", "entropy", "reward"):
            val = getattr(source, attr_name, None)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and (not drop_non_finite or isfinite(float(val))):
                key = f"{prefix}{attr_name}" if prefix else attr_name
                out.setdefault(key, float(val))
    for k, v in items:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (not drop_non_finite or isfinite(float(v))):
            key = f"{prefix}{k}" if prefix else str(k)
            out[key] = float(v)
    return out


def extract_pytrio_metrics(
    fwdbwd_result: Any = None,
    optim_result: Any = None,
    extra_metrics: Mapping[str, Any] | None = None,
    *,
    drop_non_finite: bool = True,
) -> dict[str, float]:
    """Normalize scalar metrics from PyTRIO step results."""
    metrics: dict[str, float] = {}
    metrics.update(_extract_numeric_mapping(_resolve_future(fwdbwd_result), drop_non_finite=drop_non_finite))
    metrics.update(_extract_numeric_mapping(_resolve_future(optim_result), drop_non_finite=drop_non_finite))
    if extra_metrics is not None:
        metrics.update(_extract_numeric_mapping(extra_metrics, drop_non_finite=drop_non_finite))
    return metrics


def pytrio_learning_rate_binding(
    get_params: Callable[[], Any],
    set_params: Callable[[Any], None],
) -> LearningRateBinding:
    """Bind a PyTRIO ``AdamParams`` (or :class:`PyTRIOAdamParams`) LR field."""

    def read() -> float:
        params = get_params()
        lr = getattr(params, "learning_rate", None)
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not isfinite(float(lr)):
            raise ValueError(f"PyTRIO params must expose a finite numeric learning_rate, got {lr!r}")
        return float(lr)

    def write(value: float) -> None:
        lr = float(value)
        if not isfinite(lr) or lr <= 0.0:
            raise ValueError(f"PyTRIO learning_rate must be finite and > 0, got {value!r}")
        params = get_params()
        if isinstance(params, PyTRIOAdamParams):
            set_params(replace(params, learning_rate=lr))
            return
        if hasattr(params, "model_copy") and callable(params.model_copy):
            set_params(params.model_copy(update={"learning_rate": lr}))
            return
        if hasattr(params, "_replace") and callable(params._replace):
            set_params(params._replace(learning_rate=lr))
            return
        try:
            params.learning_rate = lr
            set_params(params)
        except Exception as exc:
            raise TypeError(
                "PyTRIO params object could not be updated with a new learning_rate; "
                "pass PyTRIOAdamParams or an updatable AdamParams instance"
            ) from exc

    binding = LearningRateBinding(read, write, "pytrio.adam_params.learning_rate")
    binding.current()
    return binding


class PyTRIOControlAdapter(ForeignTrainerAdapter):
    """Thin WeTrain control-plane adapter for PyTRIO remote training loops.

    Usage::

        adapter = PyTRIOControlAdapter(bridge, learning_rate=1e-4, grad_clip_norm=1.0)
        for step in range(1, num_steps + 1):
            fwdbwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            optim_future = training_client.optim_step(adapter.current_adam_params())
            res = adapter.report_pytrio_step(fwdbwd_future, optim_future, step=step)
            if res.should_stop:
                break
    """

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        adam_params: PyTRIOAdamParams | Any | None = None,
        learning_rate: float | None = None,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-12,
        weight_decay: float = 0.0,
        grad_clip_norm: float = 0.0,
        adam_params_cls: type[Any] | None = None,
        apply_learning_rate: bool = True,
        control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        if adam_params is None:
            resolved_lr = learning_rate
            if resolved_lr is None:
                resolved_lr = bridge.state.learning_rate if bridge.state.learning_rate is not None else 1e-4
            self._adam_params = PyTRIOAdamParams(
                learning_rate=float(resolved_lr),
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=weight_decay,
                grad_clip_norm=grad_clip_norm,
            )
        elif isinstance(adam_params, PyTRIOAdamParams):
            self._adam_params = replace(adam_params)
        else:
            if adam_params_cls is None:
                adam_params_cls = type(adam_params)
            self._adam_params = PyTRIOAdamParams(
                learning_rate=float(adam_params.learning_rate),
                beta1=float(getattr(adam_params, "beta1", beta1)),
                beta2=float(getattr(adam_params, "beta2", beta2)),
                eps=float(getattr(adam_params, "eps", eps)),
                weight_decay=float(getattr(adam_params, "weight_decay", weight_decay)),
                grad_clip_norm=float(getattr(adam_params, "grad_clip_norm", grad_clip_norm)),
            )

        self._adam_params_cls = adam_params_cls
        self.pre_commit_gate = pre_commit_gate
        super().__init__(
            bridge=bridge,
            control_bindings=control_bindings or {},
            learning_rate_binding=pytrio_learning_rate_binding(self._get_params, self._set_params),
            apply_learning_rate=apply_learning_rate,
            distributed_sync=False,
            capability_name="pytrio",
        )

    def _get_params(self) -> PyTRIOAdamParams:
        return self._adam_params

    def _set_params(self, params: PyTRIOAdamParams) -> None:
        self._adam_params = params

    @property
    def adam_params(self) -> PyTRIOAdamParams:
        """Current governed :class:`PyTRIOAdamParams` snapshot."""
        return replace(self._adam_params)

    def current_adam_params(self, *, as_native: bool = True) -> Any:
        """Build the per-step ``AdamParams`` object for ``training_client.optim_step(...)``."""
        if not as_native:
            return replace(self._adam_params)
        return self._adam_params.to_pytrio(self._adam_params_cls)

    def report_step(self, metrics: Mapping[str, Any], **kwargs: Any) -> BridgeStepResult:
        kwargs.setdefault("framework", "pytrio")
        return super().report_step(metrics, **kwargs)

    def evaluate_pre_commit(
        self,
        fwdbwd_result: Any = None,
        *,
        step: int,
        extra_metrics: Mapping[str, Any] | None = None,
    ) -> PreCommitDecision:
        """Evaluate ``pre_commit_gate`` after ``forward_backward`` and before ``optim_step``."""
        if self.pre_commit_gate is None:
            return PreCommitDecision(
                commit=True,
                should_rollback=False,
                should_save_anchor=False,
                safe_anchor_path=None,
                safe_anchor_step=None,
                reason="no_gate_configured",
                triggers=[],
            )
        metrics = extract_pytrio_metrics(
            fwdbwd_result=fwdbwd_result,
            extra_metrics=extra_metrics,
            drop_non_finite=False,
        )
        decision = self.pre_commit_gate.evaluate(step=step, metrics=metrics)
        self.bridge.state.diagnostics["pre_commit_gate"] = self.pre_commit_gate.stats()
        return decision

    def report_pytrio_step(
        self,
        fwdbwd_result: Any = None,
        optim_result: Any = None,
        *,
        step: int | None = None,
        extra_metrics: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> BridgeStepResult:
        """Resolve PyTRIO futures/results, extract metrics, and run one control-plane step."""
        metrics = extract_pytrio_metrics(
            fwdbwd_result=fwdbwd_result,
            optim_result=optim_result,
            extra_metrics=extra_metrics,
        )
        return self.report_step(metrics, step=step, **kwargs)

    def save_state_and_publish(
        self,
        training_client: Any,
        *,
        step: int,
        name: str | None = None,
        required: bool = False,
    ) -> tuple[Any, Any]:
        """Save remote PyTRIO state and publish a paired WeTrain control-plane sidecar."""
        ckpt_name = name or f"wetrain-step-{step}"
        save_result = _resolve_future(training_client.save_state(name=ckpt_name))
        remote_path = (
            save_result.get("path")
            if isinstance(save_result, Mapping)
            else getattr(save_result, "path", None)
        )
        if remote_path is not None:
            self.bridge.state.diagnostics["pytrio_remote_checkpoint_path"] = str(remote_path)
            self.bridge.state.diagnostics["pytrio_remote_checkpoint_step"] = int(step)
        sidecar_path = self.publish_checkpoint(step=step, required=required)
        return save_result, sidecar_path

    def restore_state(
        self,
        training_client: Any,
        *,
        step: int,
        remote_path: str | None = None,
        restore_optimizer: bool = True,
        service_client: Any | None = None,
    ) -> Any:
        """Restore paired WeTrain control-plane sidecar and remote PyTRIO state.

        Note: PyTRIO disallows calling ``training_client.load_state*()`` in-place
        once training has started. Pass ``service_client`` for mid-run rollback
        so a fresh ``TrainingClient`` is created via
        ``create_training_client_from_state[_with_optimizer](path)`` and returned.
        """
        self.restore_checkpoint(step=step)
        self.restore_native_controls()
        resolved_path = remote_path or self.bridge.state.diagnostics.get("pytrio_remote_checkpoint_path")
        if not resolved_path:
            raise ValueError(
                "No remote PyTRIO checkpoint path available; pass remote_path explicitly "
                "or save via save_state_and_publish()."
            )
        if service_client is not None:
            factory_name = (
                "create_training_client_from_state_with_optimizer"
                if restore_optimizer
                else "create_training_client_from_state"
            )
            factory = getattr(service_client, factory_name, None)
            if callable(factory):
                return _resolve_future(factory(str(resolved_path)))
        load_fn = (
            getattr(training_client, "load_state_with_optimizer", None)
            if restore_optimizer
            else None
        )
        if not callable(load_fn):
            load_fn = getattr(training_client, "load_state", None)
        if not callable(load_fn):
            raise AttributeError(
                "training_client does not expose a callable load_state(path) or load_state_with_optimizer(path) method"
            )
        return _resolve_future(load_fn(str(resolved_path)))

    async def save_state_and_publish_async(
        self,
        training_client: Any,
        *,
        step: int,
        name: str | None = None,
        required: bool = False,
    ) -> tuple[Any, Any]:
        """Async twin of :meth:`save_state_and_publish` supporting PyTRIO double-await futures."""
        ckpt_name = name or f"wetrain-step-{step}"
        save_fn = getattr(training_client, "save_state_async", None)
        if callable(save_fn):
            save_result = await _resolve_awaitable(save_fn(name=ckpt_name))
        else:
            save_result = _resolve_future(training_client.save_state(name=ckpt_name))
        remote_path = (
            save_result.get("path")
            if isinstance(save_result, Mapping)
            else getattr(save_result, "path", None)
        )
        if remote_path is not None:
            self.bridge.state.diagnostics["pytrio_remote_checkpoint_path"] = str(remote_path)
            self.bridge.state.diagnostics["pytrio_remote_checkpoint_step"] = int(step)
        sidecar_path = self.publish_checkpoint(step=step, required=required)
        return save_result, sidecar_path

    async def restore_state_async(
        self,
        training_client: Any,
        *,
        step: int,
        remote_path: str | None = None,
        restore_optimizer: bool = True,
    ) -> Any:
        """Async twin of :meth:`restore_state` preferring ``load_state_with_optimizer_async``."""
        self.restore_checkpoint(step=step)
        self.restore_native_controls()
        resolved_path = remote_path or self.bridge.state.diagnostics.get("pytrio_remote_checkpoint_path")
        if not resolved_path:
            raise ValueError(
                "No remote PyTRIO checkpoint path available; pass remote_path explicitly "
                "or save via save_state_and_publish_async()."
            )
        candidates = (
            ("load_state_with_optimizer_async", "load_state_async", "load_state_with_optimizer", "load_state")
            if restore_optimizer
            else ("load_state_async", "load_state")
        )
        for method_name in candidates:
            load_fn = getattr(training_client, method_name, None)
            if callable(load_fn):
                return await _resolve_awaitable(load_fn(str(resolved_path)))
        raise AttributeError(
            "training_client does not expose any callable load_state[_with_optimizer][_async](path) method"
        )

    def attach_swanlab_run(self, swanlab_run: Any) -> str | None:
        """Extract and record a SwanLab run URL (or local run dir) in WeTrain diagnostics."""
        if swanlab_run is None:
            return None
        url: str | None = None
        for attr in ("url", "experiment_url"):
            direct = getattr(swanlab_run, attr, None)
            if direct:
                url = str(direct)
                break
        if url is None:
            cloud = getattr(getattr(swanlab_run, "public", None), "cloud", None)
            cloud_url = getattr(cloud, "experiment_url", None)
            if cloud_url:
                url = str(cloud_url)
        if url is None:
            run_dir = getattr(getattr(swanlab_run, "public", None), "run_dir", None)
            if run_dir:
                url = str(run_dir)
        if url is not None:
            self.bridge.state.diagnostics["swanlab_url"] = url
        return url


def build_pytrio_adapter(
    bridge: GenericTrainingBridge,
    *,
    adam_params: PyTRIOAdamParams | Any | None = None,
    learning_rate: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-12,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 0.0,
    adam_params_cls: type[Any] | None = None,
    apply_learning_rate: bool = True,
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
    pre_commit_gate: PreCommitGate | None = None,
) -> PyTRIOControlAdapter:
    """Convenience constructor for :class:`PyTRIOControlAdapter`."""
    return PyTRIOControlAdapter(
        bridge,
        adam_params=adam_params,
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        adam_params_cls=adam_params_cls,
        apply_learning_rate=apply_learning_rate,
        control_bindings=control_bindings,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "PyTRIOAdamParams",
    "PyTRIOControlAdapter",
    "build_pytrio_adapter",
    "extract_pytrio_metrics",
    "pytrio_learning_rate_binding",
]
