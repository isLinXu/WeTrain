"""Callback system for passive event-driven responses during training.

Callbacks complement agents: agents *decide* and *mutate* training state,
while callbacks *react* to lifecycle events in a read-only fashion.  Typical
uses include logging, timing, metric export, and external notifications.

Design principles
-----------------
* **Read-only** – callbacks receive a :class:`CallbackContext` that exposes
  state, graph, and event-log but never allows mutation.
* **Ordered** – callbacks run in insertion order; earlier callbacks see the
  same context as later ones.
* **Lightweight** – callbacks must not slow down the training loop.
"""

from __future__ import annotations

import logging
import time
from abc import ABC
from enum import Enum
from typing import TYPE_CHECKING, Any

from .events import EventLog
from .graph import Graph
from .state import TrainingState

if TYPE_CHECKING:
    from ..ops.tracking import TrackerHub

from ..harness import BottleneckAnalyzer, HarnessReporter, StepProfiler

logger = logging.getLogger(__name__)


class CallbackHook(str, Enum):
    """Well-defined hook points in the training lifecycle."""

    TRAIN_START = "on_train_start"
    STEP_END = "on_step_end"
    EPOCH_END = "on_epoch_end"
    GOAL_REACHED = "on_goal_reached"
    TRAIN_END = "on_train_end"
    ERROR = "on_error"


class CallbackContext:
    """Immutable-ish context passed to callbacks at each hook point."""

    __slots__ = ("_state", "_graph", "_event_log", "_step", "_hook")

    def __init__(
        self,
        state: TrainingState,
        graph: Graph,
        event_log: EventLog,
        *,
        step: int = 0,
        hook: CallbackHook = CallbackHook.STEP_END,
    ) -> None:
        self._state = state
        self._graph = graph
        self._event_log = event_log
        self._step = step
        self._hook = hook

    @property
    def state(self) -> TrainingState:
        return self._state

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def event_log(self) -> EventLog:
        return self._event_log

    @property
    def step(self) -> int:
        return self._step

    @property
    def hook(self) -> CallbackHook:
        return self._hook

    def metric(self, name: str) -> float | None:
        value = self._state.metric(name)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)


class Callback(ABC):
    """Base class for passive event-driven callbacks."""

    name: str = "callback"

    def on_train_start(self, ctx: CallbackContext) -> None:
        """Called once before the first training step."""

    def on_step_end(self, ctx: CallbackContext) -> None:
        """Called after every training step."""

    def on_epoch_end(self, ctx: CallbackContext) -> None:
        """Called when an epoch boundary is reported."""

    def on_goal_reached(self, ctx: CallbackContext) -> None:
        """Called when the training goal is reached."""

    def on_train_end(self, ctx: CallbackContext) -> None:
        """Called once after the last training step."""

    def on_error(self, ctx: CallbackContext) -> None:
        """Called when a training error occurs."""


class CallbackList:
    """Ordered collection of callbacks with lifecycle management."""

    def __init__(self, callbacks: list[Callback] | None = None) -> None:
        self._callbacks: list[Callback] = list(callbacks or [])

    @property
    def callbacks(self) -> list[Callback]:
        return list(self._callbacks)

    def append(self, callback: Callback) -> None:
        self._callbacks.append(callback)

    def __len__(self) -> int:
        return len(self._callbacks)

    def fire(self, hook: CallbackHook, ctx: CallbackContext) -> None:
        method_map: dict[CallbackHook, str] = {
            CallbackHook.TRAIN_START: "on_train_start",
            CallbackHook.STEP_END: "on_step_end",
            CallbackHook.EPOCH_END: "on_epoch_end",
            CallbackHook.GOAL_REACHED: "on_goal_reached",
            CallbackHook.TRAIN_END: "on_train_end",
            CallbackHook.ERROR: "on_error",
        }
        method_name = method_map.get(hook)
        if method_name is None:
            return
        for cb in self._callbacks:
            try:
                getattr(cb, method_name)(ctx)
            except Exception:  # noqa: BLE001
                logger.warning("Callback %s raised an exception in %s", cb.name, method_name, exc_info=True)


# ---------------------------------------------------------------------------
# Built-in callbacks
# ---------------------------------------------------------------------------


class MetricLogger(Callback):
    """Log selected metrics at regular intervals."""

    name = "metric-logger"

    def __init__(
        self,
        metrics: list[str] | None = None,
        *,
        interval: int = 1,
        logger_instance: logging.Logger | None = None,
    ) -> None:
        if interval < 1:
            raise ValueError("MetricLogger.interval must be >= 1.")
        self.metrics = metrics
        self.interval = interval
        self._logger = logger_instance or logger

    def on_step_end(self, ctx: CallbackContext) -> None:
        if ctx.step % self.interval != 0:
            return
        names = self.metrics or list(ctx.state.metrics.keys())
        parts: list[str] = []
        for name in names:
            value = ctx.metric(name)
            if value is not None:
                parts.append(f"{name}={value:.6g}")
        if parts:
            self._logger.info("[step %d] %s", ctx.step, " | ".join(parts))


class ProgressLogger(Callback):
    """Log a one-line progress summary at regular intervals."""

    name = "progress-logger"

    def __init__(
        self,
        *,
        interval: int = 10,
        logger_instance: logging.Logger | None = None,
    ) -> None:
        if interval < 1:
            raise ValueError("ProgressLogger.interval must be >= 1.")
        self.interval = interval
        self._logger = logger_instance or logger

    def on_step_end(self, ctx: CallbackContext) -> None:
        if ctx.step % self.interval != 0:
            return
        lr = ctx.state.learning_rate
        lr_str = f"lr={lr:.2e}" if lr is not None else "lr=n/a"
        status = ctx.state.status
        self._logger.info("[step %d] %s | %s", ctx.step, lr_str, status)


class TimerCallback(Callback):
    """Track wall-clock timing for training phases."""

    name = "timer"

    def __init__(self, logger_instance: logging.Logger | None = None) -> None:
        self._logger = logger_instance or logger
        self._start_time: float | None = None
        self._step_times: list[float] = []

    def on_train_start(self, ctx: CallbackContext) -> None:
        self._start_time = time.monotonic()
        self._step_times.clear()

    def on_step_end(self, ctx: CallbackContext) -> None:
        now = time.monotonic()
        if self._start_time is not None:
            self._step_times.append(now)

    def on_train_end(self, ctx: CallbackContext) -> None:
        if self._start_time is None:
            return
        total = time.monotonic() - self._start_time
        steps = len(self._step_times)
        avg_step = total / max(steps, 1)
        self._logger.info(
            "[timer] total=%.2fs | steps=%d | avg_step=%.4fs",
            total,
            steps,
            avg_step,
        )


class ProfilingCallback(Callback):
    """Integrate the Runtime Performance Harness into the callback system.

    Records step-level latency breakdowns at regular intervals and generates
    a performance report at the end of training.
    """

    name = "profiling"

    def __init__(
        self,
        interval: int = 1,
        enabled: bool = True,
        export_path: str | None = None,
    ) -> None:
        if interval < 1:
            raise ValueError("ProfilingCallback.interval must be >= 1.")
        self.interval = interval
        self.enabled = enabled
        self.export_path = export_path
        self._profiler = StepProfiler()

    def on_step_end(self, ctx: CallbackContext) -> None:
        if not self.enabled or ctx.step % self.interval != 0:
            return
        diagnostics = self._get_diagnostics(ctx.state, ctx.step)
        if diagnostics:
            self._profiler.record(ctx.step, diagnostics)

    def _get_diagnostics(self, state: TrainingState, step: int) -> dict[str, Any]:
        """Return a diagnostics dict with latency_breakdown, falling back to history."""
        breakdown = state.diagnostics.get("latency_breakdown")
        if breakdown:
            diagnostics = dict(state.diagnostics)
            for key in ("work_units", "work_unit_name"):
                if key in state.data:
                    diagnostics.setdefault(key, state.data[key])
            return diagnostics

        # Fallback: reconstruct from history for the current step
        reconstructed: dict[str, Any] = {}
        for key in (
            "data_loading_ms",
            "forward_ms",
            "backward_ms",
            "optimizer_ms",
            "metric_collection_ms",
        ):
            value = None
            for prefix in ("metrics.", ""):
                series = state.history.get(f"{prefix}{key}")
                if series:
                    for s, v in reversed(series):
                        if s == step:
                            value = v
                            break
                if value is not None:
                    break
            if value is not None:
                reconstructed[key] = value

        total = None
        for prefix in ("metrics.", ""):
            series = state.history.get(f"{prefix}step_latency_ms")
            if series:
                for s, v in reversed(series):
                    if s == step:
                        total = v
                        break
            if total is not None:
                break

        if total is not None:
            reconstructed["total_ms"] = total
        elif reconstructed:
            reconstructed["total_ms"] = sum(reconstructed.values())

        if reconstructed:
            diagnostics = {"latency_breakdown": reconstructed}
            for key in ("work_units", "work_unit_name"):
                if key in state.data:
                    diagnostics[key] = state.data[key]
            return diagnostics
        return {}

    def on_train_end(self, ctx: CallbackContext) -> None:
        if not self.enabled or (not self._profiler.records and not self._profiler.rejected_samples):
            return
        analyzer = BottleneckAnalyzer()
        analyzer.analyze(self._profiler.to_records())
        reporter = HarnessReporter(
            profiler=self._profiler,
            analyzer=analyzer,
            run_status=ctx.state.status,
            training_steps=ctx.state.step,
        )
        logger.info("\n%s", reporter.to_markdown())
        if self.export_path:
            try:
                with open(self.export_path, "w", encoding="utf-8") as f:
                    f.write(reporter.to_json())
            except Exception:  # noqa: BLE001
                logger.warning(
                    "ProfilingCallback failed to write JSON to %s",
                    self.export_path,
                    exc_info=True,
                )


class TrackingCallback(Callback):
    """Bridge WeTrain training lifecycle to external metric trackers.

    Wraps a :class:`TrackerHub` and logs metrics, system state, and
    lifecycle events to WandB / SwanLab / TensorBoard (or any combination).

    Example::

        from wetrain.ops.tracking import TrackerHub, WandBTracker, SwanLabTracker
        from wetrain.callback import TrackingCallback

        hub = TrackerHub()
        hub.add(WandBTracker(project="my-project"))
        hub.add(SwanLabTracker(project="my-project"))

        callback = TrackingCallback(
            hub,
            metrics=["loss", "accuracy"],
            interval=10,
            log_system_metrics=True,
        )
    """

    name = "tracking"

    def __init__(
        self,
        tracker_hub: TrackerHub,
        *,
        metrics: list[str] | None = None,
        interval: int = 1,
        log_on_epoch_end: bool = True,
        log_on_train_end: bool = True,
        log_system_metrics: bool = True,
        log_control_plane: bool = True,
    ) -> None:
        if interval < 1:
            raise ValueError("TrackingCallback.interval must be >= 1.")
        self.hub = tracker_hub
        self.metrics = metrics
        self.interval = interval
        self.log_on_epoch_end = log_on_epoch_end
        self.log_on_train_end = log_on_train_end
        self.log_system_metrics = log_system_metrics
        self.log_control_plane = log_control_plane
        self._train_start_time: float | None = None

    def on_train_start(self, ctx: CallbackContext) -> None:
        self._train_start_time = time.monotonic()
        # 从 graph 中提取超参数/配置并记录
        config: dict[str, Any] = {}
        for node in ctx.graph.nodes.values():
            if node.config:
                config[node.name] = dict(node.config)
        if config:
            try:
                self.hub.log_config(config)
            except Exception:  # noqa: BLE001
                logger.warning("TrackingCallback failed to log config", exc_info=True)

    def on_step_end(self, ctx: CallbackContext) -> None:
        if ctx.step % self.interval != 0:
            return
        metrics_to_log: dict[str, float] = {}

        names = self.metrics or list(ctx.state.metrics.keys())
        for name in names:
            value = ctx.metric(name)
            if value is not None:
                metrics_to_log[name] = value

        if self.log_system_metrics:
            lr = ctx.state.learning_rate
            if lr is not None:
                metrics_to_log["system/learning_rate"] = float(lr)
            if ctx.state.epoch is not None and ctx.state.epoch > 0:
                metrics_to_log["system/epoch"] = float(ctx.state.epoch)

        if self.log_control_plane:
            metrics_to_log.update(self._control_plane_metrics(ctx))

        if metrics_to_log:
            try:
                self.hub.log_scalars(metrics_to_log, step=ctx.step)
            except Exception:  # noqa: BLE001
                logger.warning("TrackingCallback failed to log at step %d", ctx.step, exc_info=True)

    def on_epoch_end(self, ctx: CallbackContext) -> None:
        if not self.log_on_epoch_end:
            return
        metrics_to_log: dict[str, float] = {}
        names = self.metrics or list(ctx.state.metrics.keys())
        for name in names:
            value = ctx.metric(name)
            if value is not None:
                metrics_to_log[f"epoch/{name}"] = value
        if ctx.state.epoch is not None:
            metrics_to_log["system/epoch"] = float(ctx.state.epoch)
        if metrics_to_log:
            try:
                self.hub.log_scalars(metrics_to_log, step=ctx.step)
            except Exception:  # noqa: BLE001
                logger.warning("TrackingCallback failed to log epoch end", exc_info=True)

    def on_train_end(self, ctx: CallbackContext) -> None:
        if self.log_on_train_end:
            total_time: float | None = None
            if self._train_start_time is not None:
                total_time = time.monotonic() - self._train_start_time
            summary: dict[str, float] = {}
            if total_time is not None:
                summary["train/total_time"] = total_time
            best = ctx.state.best_metric
            if best is not None:
                summary["train/best_metric"] = float(best)
            if summary:
                try:
                    self.hub.log_scalars(summary, step=ctx.step)
                except Exception:  # noqa: BLE001
                    logger.warning("TrackingCallback failed to log train end", exc_info=True)
        if self.log_control_plane:
            self._log_control_plane_report(ctx)
        # Emit harness performance data if available
        try:
            latency_breakdown = ctx.state.diagnostics.get("latency_breakdown")
            if latency_breakdown is not None:
                from ..harness import BottleneckAnalyzer, HarnessReporter, StepProfiler

                profiler = StepProfiler()
                total_series = (
                    ctx.state.history.get("metrics.step_latency_ms")
                    or ctx.state.history.get("step_latency_ms")
                )
                if total_series:
                    stage_keys = {
                        "data_loading_ms": ctx.state.history.get("metrics.data_loading_ms") or ctx.state.history.get("data_loading_ms"),
                        "forward_ms": ctx.state.history.get("metrics.forward_ms") or ctx.state.history.get("forward_ms"),
                        "backward_ms": ctx.state.history.get("metrics.backward_ms") or ctx.state.history.get("backward_ms"),
                        "optimizer_ms": ctx.state.history.get("metrics.optimizer_ms") or ctx.state.history.get("optimizer_ms"),
                        "metric_collection_ms": ctx.state.history.get("metrics.metric_collection_ms") or ctx.state.history.get("metric_collection_ms"),
                    }
                    stage_by_step: dict[str, dict[int, Any]] = {}
                    for stage, series in stage_keys.items():
                        if series:
                            stage_by_step[stage] = {int(step): value for step, value in series}
                    work_units_series = ctx.state.history.get("data.work_units") or ctx.state.history.get("work_units")
                    work_names_series = ctx.state.categorical_history.get("data.work_unit_name")
                    work_scopes_series = ctx.state.categorical_history.get("data.work_unit_scope")
                    work_units_by_step = {int(step): value for step, value in work_units_series or []}
                    work_names_by_step = {int(step): value for step, value in work_names_series or []}
                    work_scopes_by_step = {int(step): value for step, value in work_scopes_series or []}
                    for step, total_ms in total_series:
                        step = int(step)
                        breakdown: dict[str, Any] = {"total_ms": total_ms}
                        for stage in stage_keys:
                            breakdown[stage] = stage_by_step.get(stage, {}).get(step, 0.0)
                        if step in work_units_by_step:
                            breakdown["work_units"] = work_units_by_step[step]
                            if work_names_series and step in work_names_by_step:
                                breakdown["work_unit_name"] = work_names_by_step[step]
                            elif not work_names_series and ctx.state.data.get("work_unit_name") is not None:
                                breakdown["work_unit_name"] = ctx.state.data["work_unit_name"]
                            if work_scopes_series and step in work_scopes_by_step:
                                breakdown["work_unit_scope"] = work_scopes_by_step[step]
                            elif not work_scopes_series and ctx.state.data.get("work_unit_scope") is not None:
                                breakdown["work_unit_scope"] = ctx.state.data["work_unit_scope"]
                        elif step in work_names_by_step:
                            breakdown["work_unit_name"] = work_names_by_step[step]
                        elif ctx.state.data.get("work_unit_name") is not None:
                            breakdown["work_unit_name"] = ctx.state.data["work_unit_name"]
                            if step == ctx.state.step and ctx.state.data.get("work_units") is not None:
                                breakdown["work_units"] = ctx.state.data["work_units"]
                        profiler.record(step, {"latency_breakdown": breakdown})
                else:
                    diagnostics = ctx.state.diagnostics.to_dict()
                    for key in ("work_units", "work_unit_name", "work_unit_scope"):
                        if key in ctx.state.data:
                            diagnostics.setdefault(key, ctx.state.data[key])
                    profiler.record(ctx.state.step, diagnostics)

                analyzer = BottleneckAnalyzer()
                reporter = HarnessReporter(
                    profiler,
                    analyzer,
                    run_status=ctx.state.status,
                    training_steps=ctx.state.step,
                )
                reporter.emit_to_tracker(self.hub)
        except Exception:  # noqa: BLE001
            logger.warning("TrackingCallback failed to emit harness report", exc_info=True)
        try:
            self.hub.finish()
        except Exception:  # noqa: BLE001
            logger.warning("TrackingCallback failed to finish trackers", exc_info=True)

    @staticmethod
    def _control_plane_metrics(ctx: CallbackContext) -> dict[str, float]:
        """Collect per-step control-plane scalars from state and the event log."""
        diagnostics = ctx.state.diagnostics
        counts = diagnostics.get("intervention_counts", {})
        interventions_total = float(sum(counts.values())) if isinstance(counts, dict) else 0.0
        blocked = sum(1 for ev in ctx.event_log.events if ev.kind == "intervention_blocked")
        supervisor_rejections = sum(1 for ev in ctx.event_log.events if ev.kind == "review_blocked")
        rollbacks = sum(1 for ev in ctx.event_log.events if ev.kind == "rollback")
        metrics: dict[str, float] = {
            "control/interventions_total": interventions_total,
            "control/blocked_interventions": float(blocked + supervisor_rejections),
            "control/rollbacks": float(rollbacks),
            "control/pending_rollbacks": float(diagnostics.get("pending_rollbacks", 0) or 0),
            "control/rsi_blocked": float(bool(diagnostics.get("rsi_safety_blocked", False))),
        }
        progress = ctx.state.goal_progress
        if progress is not None:
            metrics["control/goal_progress"] = float(progress)
        return metrics

    def _log_control_plane_report(self, ctx: CallbackContext) -> None:
        """Emit final control-plane summary scalars and structured tables."""
        events = list(ctx.event_log.events)
        blocked = [ev for ev in events if ev.kind == "intervention_blocked"]
        rejections = [ev for ev in events if ev.kind == "review_blocked"]
        rsi_blocks = [ev for ev in events if ev.kind == "rsi_mutation_blocked"]
        rollbacks = [ev for ev in events if ev.kind == "rollback"]
        diagnostics = ctx.state.diagnostics
        counts = diagnostics.get("intervention_counts", {})
        interventions_total = int(sum(counts.values())) if isinstance(counts, dict) else 0

        summary = {
            "control/final_interventions_total": float(interventions_total),
            "control/final_blocked_interventions": float(len(blocked)),
            "control/final_supervisor_rejections": float(len(rejections)),
            "control/final_rsi_blocks": float(len(rsi_blocks)),
            "control/final_rollbacks": float(len(rollbacks)),
        }
        try:
            self.hub.log_scalars(summary, step=ctx.step)
        except Exception:  # noqa: BLE001
            logger.warning("TrackingCallback failed to log control-plane summary", exc_info=True)

        try:
            self.hub.log_table(
                "control_plane/governance_audit",
                ["field", "value"],
                [
                    ["interventions_total", interventions_total],
                    ["blocked_interventions", len(blocked)],
                    ["supervisor_rejections", len(rejections)],
                    ["rsi_blocks", len(rsi_blocks)],
                    ["rollbacks", len(rollbacks)],
                    ["pending_rollbacks", diagnostics.get("pending_rollbacks", 0)],
                    ["action_counts", counts],
                ],
                step=ctx.step,
            )
            timeline_rows = [
                [ev.step, ev.kind, ev.payload.get("action", ""), str(ev.payload.get("reason", ""))[:80]]
                for ev in (*blocked, *rejections, *rsi_blocks, *rollbacks)
            ]
            timeline_rows.sort(key=lambda row: row[0] if isinstance(row[0], int) else 0)
            self.hub.log_table(
                "control_plane/interventions",
                ["step", "kind", "action", "reason"],
                timeline_rows,
                step=ctx.step,
            )
            outcomes = diagnostics.get("mutation_outcomes", [])
            if isinstance(outcomes, list) and outcomes:
                self.hub.log_table(
                    "control_plane/outcomes",
                    ["action", "category", "reward", "rolled_back", "reason"],
                    [
                        [
                            o.get("action", ""),
                            o.get("category", ""),
                            o.get("reward", o.get("causal_effect", "")),
                            o.get("rolled_back", ""),
                            str(o.get("reason", ""))[:80],
                        ]
                        for o in outcomes
                        if isinstance(o, dict)
                    ],
                    step=ctx.step,
                )
        except Exception:  # noqa: BLE001
            logger.warning("TrackingCallback failed to log control-plane tables", exc_info=True)

    def on_error(self, ctx: CallbackContext) -> None:
        try:
            self.hub.log_scalars({"system/error": 1.0}, step=ctx.step)
            self.hub.finish()
        except Exception:  # noqa: BLE001
            logger.warning("TrackingCallback failed on error hook", exc_info=True)
