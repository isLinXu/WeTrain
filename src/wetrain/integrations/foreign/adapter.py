"""Core ForeignTrainerAdapter lifecycle: step observation, evaluation, errors, and session."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from ...core.bridge import BridgeStepResult, GenericTrainingBridge
from ...core.runtime_types import RuntimeResult
from ...governance import canonical_action
from ...governance.capabilities import (
    DataWeightsBinding,
    LearningRateBinding,
    NativeActionBinding,
    NativeControlBinding,
)
from ...governance.step_validation import step_sync_marker, validate_step_index
from .._control_sync import ControlStepSync
from .._work_units import aggregate_work_unit_declarations, normalize_work_unit_declaration
from ..collectives import ForeignCollective, validate_foreign_collective
from .capabilities import _ForeignCapabilitiesMixin
from .checkpoint import _ForeignCheckpointMixin
from .types import _CONTROL_STATE_FIELDS, DEFAULT_SAFE_ACTIONS, AppliedMutation
from .writeback import _ForeignWritebackMixin


@dataclass
class ForeignTrainerAdapter(
    _ForeignCapabilitiesMixin,
    _ForeignCheckpointMixin,
    _ForeignWritebackMixin,
):
    """Thin control-plane wrapper around :class:`GenericTrainingBridge`.

    Typical loop::

        adapter = ForeignTrainerAdapter(bridge=exp.bridge(), optimizer=opt)
        for step, batch in enumerate(loader, start=1):
            loss = train_one_step(batch)
            result = adapter.report_step({"loss": float(loss)}, step=step, learning_rate=opt.param_groups[0]["lr"])
            if result.should_stop:
                break
        adapter.finish()
    """

    bridge: GenericTrainingBridge
    optimizer: Any | None = None
    trainer_args: Any | None = None
    apply_learning_rate: bool = True
    safe_actions: tuple[str, ...] = DEFAULT_SAFE_ACTIONS
    writeback_hooks: dict[str, Callable[[Any], None]] = field(default_factory=dict)
    distributed_sync: bool = True
    distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None
    distributed_metric_reducer_id: str | None = None
    applied: list[AppliedMutation] = field(default_factory=list)
    learning_rate_binding: LearningRateBinding | None = None
    control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] = field(
        default_factory=dict
    )
    capability_name: str = "foreign"
    distributed_collective: ForeignCollective | None = None
    _control_sequence: int = field(default=0, init=False, repr=False)
    _control_failed: bool = field(default=False, init=False, repr=False)
    _native_controls_restore_pending: bool = field(default=False, init=False, repr=False)
    _finishing: bool = field(default=False, init=False, repr=False)
    _native_training_session_active: bool = field(default=False, init=False, repr=False)
    _pending_finish_requested: bool = field(default=False, init=False, repr=False)
    _pending_finish_status: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.capability_name, str) or not self.capability_name.strip():
            raise ValueError("capability_name must be a non-empty string")
        if self.distributed_metric_reducer is None:
            if self.distributed_metric_reducer_id is not None:
                raise ValueError("distributed_metric_reducer_id requires a metric reducer")
        elif not callable(self.distributed_metric_reducer):
            raise TypeError("distributed_metric_reducer must be callable")
        elif not isinstance(self.distributed_metric_reducer_id, str) or not self.distributed_metric_reducer_id.strip():
            raise ValueError("a non-empty distributed_metric_reducer_id is required with a metric reducer")
        if self.distributed_collective is not None:
            validate_foreign_collective(self.distributed_collective)
        if self.optimizer is not None and self.learning_rate_binding is not None:
            raise ValueError("Choose optimizer or learning_rate_binding, not both")
        normalized_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] = {}
        for action, binding in self.control_bindings.items():
            if not isinstance(binding, (NativeControlBinding, DataWeightsBinding, NativeActionBinding)):
                raise TypeError("control_bindings values must be supported native control bindings")
            key = canonical_action(action)
            if key != binding.action:
                raise ValueError(f"Control binding key {key!r} does not match binding action {binding.action!r}")
            if key in normalized_bindings:
                raise ValueError(f"Duplicate native control binding for {key}")
            if self._hook_for(key) is not None:
                raise ValueError(f"Use either a NativeControlBinding or a write-back hook for {key}, not both")
            if isinstance(binding, NativeActionBinding) and self._rollback_tracks_action(key):
                raise ValueError(
                    f"RollbackPolicy cannot watch {key}: NativeActionBinding has no compensation contract"
                )
            normalized_bindings[key] = binding
        self.control_bindings = normalized_bindings
        allowed = {canonical_action(action) for action in self.safe_actions}
        self.safe_actions = (*self.safe_actions, *(action for action in normalized_bindings if action not in allowed))
        self.bridge.mutations.capability_provider = self.capabilities
        self.bridge.mutations.native_action_normalizer = self._normalize_native_action

    def report_step(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int | None = None,
        epoch: int | None = None,
        learning_rate: float | None = None,
        grad_norm: float | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        run_agents: bool = True,
        save_checkpoint: bool = True,
        framework: str | None = None,
        _evaluation: bool = False,
    ) -> BridgeStepResult:
        """Report a step; distributed callers must enter collectively on all ranks.

        Checkpoints are published only after external write-back succeeds on
        every rank. Failures latch the adapter until framework-owned recovery
        and construction of a new adapter.
        """
        if self._control_failed:
            raise RuntimeError("foreign control recovery is required; rebuild the adapter after framework recovery")
        result: BridgeStepResult | None = None
        phase = "native-control-read"
        is_dist = False
        try:
            distributed_active, rank, dist_mod = self._dist_info()
            is_dist = distributed_active and self.distributed_sync
            if not is_dist:
                dist_mod = None
            sync = None
            if is_dist:
                assert dist_mod is not None
                sync = ControlStepSync(dist_mod, self._control_sequence, step_sync_marker(step))
            observed_metrics: Mapping[str, Any] = metrics

            def preflight() -> dict[str, Any]:
                if step is not None:
                    validate_step_index(step)
                if _evaluation:
                    self._validate_evaluation_observation(metrics, step)
                if sync is not None:
                    normalized_metrics, metric_signature = self._normalize_distributed_metrics(metrics)
                else:
                    normalized_metrics, metric_signature = None, None
                work_unit = normalize_work_unit_declaration(data or {})
                if distributed_active and not self.distributed_sync and work_unit is not None:
                    raise ValueError("distributed work-unit evidence requires distributed_sync=True")
                return {
                    "native_controls": self._read_bound_control_values(),
                    "work_unit": work_unit,
                    "metrics": normalized_metrics,
                    "metric_signature": metric_signature,
                    "metric_reducer_id": self.distributed_metric_reducer_id,
                    "observation_kind": "evaluation" if _evaluation else "training",
                }

            preflight_values = (
                sync.gather("native-control-read", preflight)
                if sync is not None
                else [preflight()]
            )
            observation_kinds = {value["observation_kind"] for value in preflight_values}
            if len(observation_kinds) != 1:
                raise ValueError("foreign observation kind differs across ranks")
            reducer_ids = {value["metric_reducer_id"] for value in preflight_values}
            if len(reducer_ids) != 1:
                raise ValueError("distributed metric reducer configuration differs across ranks")
            if sync is not None:
                metric_signature = preflight_values[0]["metric_signature"]
                metric_signatures = [value["metric_signature"] for value in preflight_values]
                if any(value != metric_signature for value in metric_signatures[1:]):
                    reducer = self.distributed_metric_reducer
                    if reducer is None:
                        raise ValueError(
                            "distributed metrics differ across ranks; configure a metric reducer or aggregate "
                            "rank-local values in the framework before reporting them to WeTrain"
                        )
                    rank_metrics = [value["metrics"] for value in preflight_values]

                    def reduce_metrics() -> tuple[tuple[str, str, Any], ...]:
                        nonlocal observed_metrics
                        reduced = reducer(rank_metrics)
                        observed_metrics, signature = self._normalize_distributed_metrics(reduced)
                        return signature

                    phase = "distributed-metric-reduction"
                    sync.run(
                        "distributed-metric-reduction",
                        reduce_metrics,
                        require_equal=True,
                        equal_value_name="distributed metric reducer results",
                    )
                    phase = "native-control-read"
                else:
                    observed_metrics = preflight_values[0]["metrics"]
            else:
                observed_metrics = metrics
            bound_control_values = preflight_values[0]["native_controls"]
            if any(value["native_controls"] != bound_control_values for value in preflight_values[1:]):
                raise ValueError("native control values differ across ranks")
            observed_data = dict(data or {})
            for key in ("work_units", "work_unit_name", "work_unit_scope"):
                observed_data.pop(key, None)
            observed_data.update(
                aggregate_work_unit_declarations([value["work_unit"] for value in preflight_values])
            )
            phase = "observe"

            def observe() -> tuple[BridgeStepResult, dict[str, Any], bytes | None]:
                if self._control_failed:
                    raise RuntimeError("foreign control recovery is required; rebuild the adapter after framework recovery")
                if self._native_controls_restore_pending:
                    raise RuntimeError(
                        "native controls from the restored WeTrain sidecar have not been reapplied; "
                        "call restore_native_controls() before training"
                    )
                metric_payload: dict[str, Any] = dict(observed_metrics)
                if grad_norm is not None and "gradient_norm" not in metric_payload:
                    metric_payload["gradient_norm"] = float(grad_norm)
                lr = learning_rate if learning_rate is not None else self.current_learning_rate()
                optimization: dict[str, Any] = {}
                if lr is not None:
                    optimization["learning_rate"] = float(lr)
                custom_native_actions: dict[str, Any] = {}
                for action, value in bound_control_values.items():
                    if action not in _CONTROL_STATE_FIELDS:
                        binding = self.control_bindings.get(action)
                        if not isinstance(binding, NativeActionBinding):
                            raise ValueError(f"No observation contract is declared for native action {action}")
                        custom_native_actions[action] = {
                            "binding_id": binding.binding_id,
                            "value": value,
                        }
                        continue
                    layer, field_name = _CONTROL_STATE_FIELDS[action]
                    if layer == "optimization":
                        optimization[field_name] = value
                    else:
                        observed_data[field_name] = value
                diag: dict[str, Any] = dict(diagnostics or {})
                diag.setdefault("observation_kind", "training")
                if _evaluation:
                    diag["observation_kind"] = "evaluation"
                if framework:
                    diag.setdefault("framework", framework)
                if custom_native_actions:
                    diag["foreign_native_action_controls"] = custom_native_actions
                callback_error = diag.pop("_foreign_callback_preflight_error", None)
                if callback_error is not None:
                    raise RuntimeError(f"foreign callback preflight failed: {callback_error}")
                diag["backend_capabilities"] = self.capabilities().to_dict()
                observed = self.bridge.observe_step(
                    step=step,
                    epoch=epoch,
                    metrics=metric_payload,
                    optimization=optimization or None,
                    diagnostics=diag or None,
                    runtime=runtime,
                    data=observed_data or None,
                    run_agents=run_agents and (not is_dist or rank == 0),
                    save_checkpoint=False,
                )
                if observed.state.status == "failed" or observed.state.diagnostics.get("mutation_recovery_required"):
                    raise RuntimeError("bridge failed during observation")
                payload = self._control_payload(observed, save_checkpoint=save_checkpoint)
                encoded = sync.encode(payload) if sync is not None and rank == 0 else None
                return observed, payload, encoded

            result, payload, encoded = sync.run(phase, observe) if sync is not None else observe()

            def prepare_write_back() -> dict[str, Any]:
                assert result is not None
                committed = sync.broadcast(encoded) if sync is not None else payload
                if committed["writeback_contract"] != self._writeback_contract():
                    raise ValueError("foreign write-back configuration differs between ranks")
                if is_dist and rank != 0:
                    self._restore_control_payload(result, committed)
                return committed

            phase = "write-back"
            # Keep native writes behind a collective Agent/configuration preflight.
            committed = (
                sync.run("write-back-prepare", prepare_write_back)
                if sync is not None
                else prepare_write_back()
            )

            def write_back() -> None:
                assert result is not None
                self.apply_safe_mutations(result)

            if sync is not None:
                sync.run(phase, write_back)
            else:
                write_back()
            should_save = bool(committed["save_checkpoint"])
            if should_save:
                phase = "checkpoint"

                def checkpoint() -> None:
                    if not is_dist or rank == 0:
                        self.bridge.save_checkpoint()

                if sync is not None:
                    sync.run(phase, checkpoint)
                else:
                    checkpoint()
            self._control_sequence += 1
            return result
        except Exception as exc:  # noqa: BLE001
            first_failure = not self._control_failed
            self._control_failed = True
            self.bridge.state.status = "failed"
            self.bridge.state.diagnostics["mutation_recovery_required"] = True
            if first_failure:
                self.bridge.state.diagnostics["foreign_control_error"] = {
                    "phase": phase,
                    "sequence": self._control_sequence,
                    "exception": repr(exc),
                }
                if phase == "write-back":
                    self.bridge.state.diagnostics["foreign_writeback_error"] = repr(exc)
                if is_dist:
                    self.bridge.state.diagnostics["distributed_sync_error"] = repr(exc)
            if result is not None:
                result.should_stop = True
            raise RuntimeError(f"Foreign {phase} failed; training must stop: {exc}") from exc

    def report_evaluation(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int,
        epoch: int | None = None,
        learning_rate: float | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        run_agents: bool = True,
        framework: str | None = None,
    ) -> BridgeStepResult:
        """Report evaluation metrics at the current native update boundary.

        Evaluation does not advance the optimizer step or publish a checkpoint.
        The caller must report the exact current WeTrain/native step so an
        evaluation result cannot be mistaken for a training update. A governed
        mutation is still applied before the framework's next training update.
        """
        distributed_active, _rank, _dist_mod = self._dist_info()
        if not (distributed_active and self.distributed_sync):
            self._validate_evaluation_observation(metrics, step)
        return self.report_step(
            metrics,
            step=step,
            epoch=epoch,
            learning_rate=learning_rate,
            diagnostics=diagnostics,
            run_agents=run_agents,
            save_checkpoint=False,
            framework=framework,
            _evaluation=True,
        )

    def _validate_evaluation_observation(self, metrics: Mapping[str, Any], step: int | None) -> None:
        if step is None or validate_step_index(step) != validate_step_index(
            self.bridge.state.step, name="state step"
        ):
            raise ValueError(
                f"evaluation step {step!r} must match the current training step {self.bridge.state.step}"
            )
        if not isinstance(metrics, Mapping):
            raise TypeError("evaluation metrics must be a mapping")
        if self.bridge.goal.primary_metric not in metrics:
            raise ValueError(
                "evaluation metrics must include the active goal metric "
                f"{self.bridge.goal.primary_metric!r}"
            )

    @staticmethod
    def _normalize_distributed_metrics(
        metrics: Mapping[str, Any],
    ) -> tuple[dict[str, Any], tuple[tuple[str, str, Any], ...]]:
        if not isinstance(metrics, Mapping):
            raise TypeError("distributed metrics must be a mapping of scalar values")
        normalized_metrics: dict[str, Any] = {}
        signature: list[tuple[str, str, Any]] = []
        for name, raw_value in metrics.items():
            if not isinstance(name, str):
                raise TypeError("distributed metric names must be strings")
            value = raw_value
            kind: str
            normalized: Any
            if not isinstance(value, (bool, int, float, str)) and value is not None:
                item = getattr(value, "item", None)
                if not callable(item):
                    raise TypeError(f"distributed metric {name!r} must be a scalar value")
                try:
                    value = item()
                except Exception as exc:  # noqa: BLE001
                    raise TypeError(f"distributed metric {name!r} must be a scalar value") from exc
            if value is None:
                kind, normalized = "none", None
            elif isinstance(value, bool):
                kind, normalized = "bool", value
            elif isinstance(value, int):
                kind, normalized = "int", value
            elif isinstance(value, float):
                kind = "float"
                normalized = value if isfinite(value) else repr(value)
            elif isinstance(value, str):
                kind, normalized = "str", value
            else:
                raise TypeError(f"distributed metric {name!r} must be a scalar value")
            normalized_metrics[name] = value
            signature.append((name, kind, normalized))
        return dict(sorted(normalized_metrics.items())), tuple(sorted(signature))

    def observe_error(self, exc: BaseException) -> bool:
        """Record a native failure and require framework-owned recovery.

        A WeTrain sidecar does not prove that the framework's model, optimizer,
        sampler, or worker state can be restored. Native failures therefore
        cannot be marked recoverable from the presence of a control checkpoint.
        Restore the native checkpoint and matching sidecar, then construct a new
        adapter before resuming.
        """
        if self._control_failed:
            return False
        if self.bridge._finished:
            return self.bridge.observe_error(exc, can_recover=False)
        self._control_failed = True
        try:
            self.bridge.observe_error(exc, can_recover=False)
        except Exception as observer_error:  # noqa: BLE001
            self.bridge.state.diagnostics["foreign_error_observer_exception"] = repr(observer_error)
        self.bridge.state.status = "failed"
        self.bridge.state.diagnostics["mutation_recovery_required"] = True
        self.bridge.state.diagnostics["foreign_control_error"] = {
            "phase": "native-training",
            "sequence": self._control_sequence,
            "exception": repr(exc),
        }
        return False

    @contextmanager
    def native_training_session(self) -> Iterator[None]:
        """Guard one framework-owned train/fit call and finalize its lifecycle.

        Wrap the native call when its callback API has no reliable exception
        hook. Callback calls to :meth:`finish` are deferred until the wrapped
        call returns; an uncaught native exception instead marks the adapter
        failed and is re-raised. A new adapter is required after native recovery.
        """
        if self._native_training_session_active:
            raise RuntimeError("native_training_session cannot be nested")
        if self._finishing or self.bridge._finished:
            raise RuntimeError("cannot start native_training_session after adapter finish")

        self._native_training_session_active = True
        self._pending_finish_requested = False
        self._pending_finish_status = None
        try:
            yield
        except BaseException as exc:
            try:
                failures = self._native_training_session_errors(exc)
                self.bridge.state.diagnostics["native_training_session_errors"] = failures
            except Exception as sync_error:  # noqa: BLE001
                self.bridge.state.diagnostics["distributed_sync_error"] = repr(sync_error)
            self._fail_native_training_session(exc)
            raise
        else:
            try:
                failures = self._native_training_session_errors(None)
            except Exception as sync_error:  # noqa: BLE001
                self.bridge.state.diagnostics["distributed_sync_error"] = repr(sync_error)
                self._fail_native_training_session(sync_error)
                raise
            if failures:
                self.bridge.state.diagnostics["native_training_session_errors"] = failures
                remote_error = RuntimeError(
                    "Native training failed on distributed rank(s): " + "; ".join(failures)
                )
                self._fail_native_training_session(remote_error)
                raise remote_error
            status = self._pending_finish_status if self._pending_finish_requested else None
            self._native_training_session_active = False
            self._pending_finish_requested = False
            self._pending_finish_status = None
            self.finish(status=status)

    def _native_training_session_errors(self, exc: BaseException | None) -> list[str]:
        is_dist, rank, dist_mod = self._dist_info()
        if not is_dist or not self.distributed_sync:
            return [] if exc is None else [f"rank {rank}: {exc!r}"]
        assert dist_mod is not None
        sync = ControlStepSync(dist_mod, self._control_sequence, step=None)
        reports = sync.gather(
            "native-training-session-exit",
            lambda: {"rank": rank, "exception": repr(exc) if exc is not None else None},
        )
        return [
            f"rank {report['rank']}: {report['exception']}"
            for report in reports
            if report["exception"] is not None
        ]

    def _fail_native_training_session(self, exc: BaseException) -> None:
        self.observe_error(exc)
        self._native_training_session_active = False
        self._pending_finish_requested = False
        self._pending_finish_status = None
        try:
            self.finish(status="failed")
        except Exception as finish_error:  # noqa: BLE001
            self.bridge.state.diagnostics["foreign_finalization_error"] = repr(finish_error)

    def finish(self, *, status: str | None = None) -> RuntimeResult:
        if self._native_training_session_active:
            if status is not None or not self._pending_finish_requested:
                self._pending_finish_status = status
            self._pending_finish_requested = True
            self._finishing = True
            return RuntimeResult(
                state=self.bridge.state,
                graph=self.bridge.graph,
                events=self.bridge.event_log,
                report=self.bridge.report,
                agent_plan=self.bridge.agent_plan,
            )
        self._finishing = True
        if self._control_failed:
            return self.bridge.finish(status="failed", run_agents=False)
        return self.bridge.finish(status=status)
