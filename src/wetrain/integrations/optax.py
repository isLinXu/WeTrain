"""Thin host-boundary control for JAX/Optax training loops.

No optional framework is imported when importing this module. Optax owns all
updates and optimizer state; callers publish each newly returned state before
reporting a step and pass the possibly replaced state to the next native update.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

from ..core.bridge import BridgeStepResult, GenericTrainingBridge
from ..governance.capabilities import DataWeightsBinding, LearningRateBinding, NativeActionBinding, NativeControlBinding
from .collectives import ForeignCollective, validate_foreign_collective
from .foreign import ForeignTrainerAdapter


def optax_learning_rate_binding(
    get_optimizer_state: Callable[[], Any],
    set_optimizer_state: Callable[[Any], None],
) -> LearningRateBinding:
    """Bind an outer ``optax.inject_hyperparams`` state with an unscheduled LR.

    Updates replace the state and hyperparams mapping, retaining count, schedule
    states and inner optimizer state. The callbacks must expose the live state,
    not the state captured when the binding was constructed.
    """

    def inspect_state() -> tuple[Any, Any]:
        state = get_optimizer_state()
        hyperparams = getattr(state, "hyperparams", None)
        schedules = getattr(state, "hyperparams_states", None)
        if not isinstance(hyperparams, Mapping) or "learning_rate" not in hyperparams:
            raise ValueError("Optax control requires an outer inject_hyperparams state containing learning_rate")
        if not isinstance(schedules, Mapping) or not callable(getattr(state, "_replace", None)):
            raise ValueError("Optax control requires a replaceable InjectStatefulHyperparamsState")
        if "learning_rate" in schedules:
            raise ValueError("Scheduled Optax learning_rate cannot be manually controlled; use an unscheduled LR")
        value = hyperparams["learning_rate"]
        if getattr(value, "shape", ()) != ():
            raise ValueError("Optax learning_rate must be a scalar; replicated/vector LR is unsupported")
        dtype = getattr(value, "dtype", None)
        if isinstance(value, (int, bool)) or (dtype is not None and (dtype.kind != "f" or dtype.itemsize < 4)):
            raise ValueError("Optax controlled LR requires float32 or float64; set hyperparam_dtype accordingly")
        addressable_shards = getattr(value, "addressable_shards", None)
        fully_addressable = getattr(value, "is_fully_addressable", True)
        if not fully_addressable and addressable_shards is None:
            raise ValueError("Non-addressable distributed Optax LR has no local scalar shard")
        if addressable_shards is not None:
            if len(addressable_shards) != 1:
                raise ValueError("Optax control currently requires one addressable LR shard per process")
            shard_value = addressable_shards[0].data
            if getattr(shard_value, "shape", ()) != ():
                raise ValueError("Optax learning_rate must have one scalar shard per process")
        devices = getattr(value, "devices", None)
        if addressable_shards is None and callable(devices) and len(devices()) != 1:
            raise ValueError("Optax control currently requires a single-device LR")
        return state, value

    def read() -> float:
        _, value = inspect_state()
        addressable_shards = getattr(value, "addressable_shards", None)
        if addressable_shards is not None:
            return float(addressable_shards[0].data)
        return float(value)

    def write(value: float) -> None:
        state, previous = inspect_state()
        dtype = getattr(previous, "dtype", None)
        if dtype is None:
            converted: Any = float(value)
        else:
            jax = import_module("jax")
            jnp = import_module("jax.numpy")

            converted = jnp.asarray(value, dtype=dtype)
            addressable_shards = getattr(previous, "addressable_shards", None)
            if addressable_shards is not None and not getattr(previous, "is_fully_addressable", True):
                numpy = import_module("numpy")
                local_value = numpy.asarray(value, dtype=dtype)
                converted = jax.make_array_from_process_local_data(
                    previous.sharding,
                    local_value,
                    global_shape=(),
                )
            else:
                devices = getattr(previous, "devices", None)
                if callable(devices):
                    converted = jax.device_put(converted, addressable_shards[0].device if addressable_shards else next(iter(devices())))
        updated = dict(state.hyperparams)
        updated["learning_rate"] = converted
        set_optimizer_state(state._replace(hyperparams=updated))

    binding = LearningRateBinding(read, write, "optax.hyperparams.learning_rate")
    binding.current()  # Reject schedules/unsupported state before attaching to a bridge.
    return binding


class OptaxLoopAdapter(ForeignTrainerAdapter):
    """Observe after native/JIT updates; write only an explicitly injected LR.

    Multi-process JAX runs require a matching ``ForeignCollective`` for control
    synchronization. JAX still owns distributed array and optimizer execution.
    """

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        get_optimizer_state: Callable[[], Any],
        set_optimizer_state: Callable[[Any], None],
        apply_learning_rate: bool = True,
        control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
        distributed_collective: ForeignCollective | None = None,
    ) -> None:
        try:
            jax = import_module("jax")
        except ImportError as exc:
            raise ImportError("OptaxLoopAdapter requires optional JAX and Optax; install the jax extra") from exc
        process_count = int(jax.process_count())
        process_index_getter = getattr(jax, "process_index", None)
        if callable(process_index_getter):
            process_index = int(process_index_getter())
        elif process_count == 1:
            process_index = 0
        else:
            raise ValueError("Multi-process JAX control requires jax.process_index() after distributed initialization")
        if process_count > 1 and distributed_collective is None:
            raise ValueError("JAX multi-host Optax control requires an explicit distributed_collective")
        distributed_sync = False
        if distributed_collective is not None:
            rank, world_size = validate_foreign_collective(distributed_collective)
            if rank != process_index or world_size != process_count:
                raise ValueError("distributed_collective rank/world_size must match the initialized JAX process group")
            distributed_sync = world_size > 1
        super().__init__(
            bridge=bridge,
            control_bindings=control_bindings or {},
            learning_rate_binding=optax_learning_rate_binding(get_optimizer_state, set_optimizer_state),
            apply_learning_rate=apply_learning_rate,
            distributed_sync=distributed_sync,
            distributed_collective=distributed_collective,
            capability_name="jax-optax",
        )

    def report_step(self, metrics: Mapping[str, Any], **kwargs: Any) -> BridgeStepResult:
        if self.distributed_sync and self.distributed_collective is None:
            raise ValueError(
                "OptaxLoopAdapter cannot use torch distributed control synchronization; "
                "pass a JAX ForeignCollective for multi-host control"
            )
        kwargs.setdefault("framework", "jax-optax")
        return super().report_step(metrics, **kwargs)
