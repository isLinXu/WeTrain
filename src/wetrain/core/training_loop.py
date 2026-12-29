from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .callback import CallbackContext, CallbackHook, CallbackList
from .goal import _finite_metric_value
from .runtime_types import RuntimeContext, RuntimeResult, TrainingLoopRuntime
from .state import TrainingState


@dataclass(slots=True)
class TrainingLoop:
    """Own the step loop while Runtime keeps configuration and artifact duties."""

    runtime: TrainingLoopRuntime

    def run(self, agents: list[Any] | None = None) -> RuntimeResult:
        # Keep the public loop entrypoint safe even when called without Runtime.run().
        runtime = self.runtime
        runtime._require_checkpoint_recovery()
        if agents is None:
            agents = getattr(runtime, "agents", [])
        else:
            runtime.agents = agents
        agents = agents or []
        previous_worker = runtime._active_async_agent_worker
        if previous_worker is not None and not previous_worker.checkpoint_safe():
            raise RuntimeError("Cannot restart training while async Agent work or outcomes remain unresolved")
        async_worker = runtime.active_agent_orchestrator().start_async_agent_worker(agents)
        runtime._active_async_agent_worker = async_worker

        # One-shot resume flag: keep the checkpoint-restored state instead of
        # rebuilding it, and continue the loop from the restored step.
        resumed = bool(getattr(runtime, "resumed", False)) and runtime.state.step > 0
        if resumed:
            runtime.resumed = False
            state = runtime.state
            state.status = "running"
            state.learning_rate = runtime.learning_rate() or state.learning_rate
        else:
            runtime.state = TrainingState(
                status="running",
                learning_rate=runtime.learning_rate(),
                history_config=runtime.state_history_config,
            )
        self._apply_runtime_capabilities()

        best_metric = _finite_metric_value(runtime.state.best_metric) if resumed else None
        runtime.state.best_metric = best_metric
        best_value: float | None = best_metric
        start_step = runtime.state.step if resumed else 0

        if runtime.agent_plan is not None:
            runtime.event_log.emit("agent_plan", "agent plan prepared", step=0, plan=runtime.agent_plan)
        if resumed:
            runtime.event_log.emit(
                "runtime",
                "training resumed from checkpoint",
                step=start_step,
                best_metric=best_metric,
            )
        runtime.event_log.emit("runtime", "training started", step=start_step, graph=runtime.graph.snapshot())
        self._fire_callbacks(runtime, CallbackHook.TRAIN_START, step=start_step)
        try:
            recovery_attempts: dict[int, int] = {}
            while runtime.state.step < runtime.goal.max_steps:
                runtime.mutations.results.clear()
                step = runtime.state.step + 1
                runtime.state.step = step
                runtime.state.learning_rate = runtime.learning_rate()
                context = RuntimeContext(graph=runtime.graph, state=runtime.state, runtime=runtime)
                try:
                    outputs = runtime.step_fn(context)
                except Exception as exc:  # noqa: BLE001
                    recovered, async_worker = self._handle_step_error(agents, async_worker, step, exc)
                    if recovered:
                        recovery_attempts[step] = recovery_attempts.get(step, 0) + 1
                        if recovery_attempts[step] <= 3:
                            best_metric = best_value = runtime.state.best_metric
                            continue
                        runtime.state.diagnostics["recovery_exhausted"] = True
                    runtime.state.status = "failed"
                    break

                recovery_attempts.pop(step, None)
                primary = self._update_state(outputs)
                best_metric, best_value = self._track_best_metric(primary, best_metric, best_value)
                runtime.state.best_metric = best_metric
                runtime.state.goal_progress = runtime.goal.progress(primary, best_metric)
                runtime.state.record_history(step)

                self._emit_step(step, primary)
                self._fire_callbacks(runtime, CallbackHook.STEP_END, step=step)
                self._maybe_fire_epoch_end(runtime, step)

                goal_reached = primary is not None and runtime.goal.reached(primary)
                self._handle_agents_after_step(agents, async_worker, step, goal_reached)
                if not runtime.state.diagnostics.get("mutation_recovery_required"):
                    runtime.save_checkpoint()

                if goal_reached and not runtime.state.diagnostics.get("mutation_recovery_required"):
                    runtime.state.status = "goal_reached"
                    self._fire_callbacks(runtime, CallbackHook.GOAL_REACHED, step=step)
                    runtime.event_log.emit(
                        "runtime",
                        "goal reached; training stopped early",
                        step=step,
                        metric=runtime.goal.primary_metric,
                        value=primary,
                    )
                    break
                if runtime.state.status == "max_steps_reached" and runtime.state.diagnostics.get("early_stopped"):
                    runtime.event_log.emit(
                        "runtime",
                        "agent requested early training stop",
                        step=step,
                        reason=runtime.state.diagnostics.get("early_stop_reason"),
                    )
                    break
                if runtime.state.status in {"failed", "error", "stopped", "stopped_by_operator"}:
                    break

            if runtime.state.status == "running":
                runtime.state.status = "max_steps_reached"
            self._finish_agents(agents, async_worker)
            if runtime.state.diagnostics.get("mutation_recovery_required"):
                runtime.state.status = "failed"
            self._fire_callbacks(runtime, CallbackHook.TRAIN_END, step=runtime.state.step)
            runtime.event_log.emit("runtime", "training finished", step=runtime.state.step, status=runtime.state.status)
            if runtime.state.status not in {"failed", "error"} and not runtime.state.diagnostics.get("mutation_recovery_required"):
                runtime.save_checkpoint()
            return runtime.finish_result()
        finally:
            if async_worker is not None:
                async_worker.stop(wait=False)
                if async_worker.checkpoint_safe():
                    runtime._active_async_agent_worker = None
            else:
                runtime._active_async_agent_worker = None
            if runtime.backend is not None and hasattr(runtime.backend, "shutdown"):
                runtime.backend.shutdown()

    def _apply_runtime_capabilities(self) -> None:
        runtime = self.runtime
        if runtime.backend is None or not hasattr(runtime.backend, "runtime_capabilities"):
            return
        capabilities = runtime.backend.runtime_capabilities()
        runtime.state.runtime.update(
            {
                "amp_enabled": float(bool(capabilities.get("amp_enabled", False))),
                "compile_enabled": float(bool(capabilities.get("compile_enabled", False))),
                "amp_requested": float(bool(capabilities.get("amp_requested", False))),
                "compile_requested": float(bool(capabilities.get("compile_requested", False))),
                "distributed_requested": float(bool(capabilities.get("distributed_requested", False))),
                "distributed_supported": float(bool(capabilities.get("distributed_supported", False))),
                "world_size": float(capabilities.get("world_size", 1)),
                "rank": float(capabilities.get("rank", 0)),
            }
        )
        runtime.state.diagnostics.update(capabilities)
        if capabilities.get("distributed_requested", False) and not capabilities.get("distributed_supported", False):
            reason = getattr(runtime.backend, "_distributed_fallback_reason", None)
            runtime.state.diagnostics["execution_warning"] = (
                str(reason)
                if reason
                else "distributed execution requested but not activated in this runtime"
            )
            runtime.event_log.emit(
                "execution_warning",
                runtime.state.diagnostics["execution_warning"],
                step=runtime.state.step,
            )

    def _handle_step_error(
        self,
        agents: list[Any],
        async_worker: Any | None,
        step: int,
        exc: Exception,
    ) -> tuple[bool, Any | None]:
        runtime = self.runtime
        runtime.state.status = "error"
        runtime.state.diagnostics["exception"] = repr(exc)
        runtime.state.diagnostics["can_recover"] = runtime.checkpoint_manager is not None
        runtime.event_log.emit(
            "runtime_error",
            "step function raised an exception",
            step=step,
            exception=repr(exc),
        )
        self._fire_callbacks(runtime, CallbackHook.ERROR, step=step)
        if async_worker is not None:
            async_worker.stop(wait=True)
            runtime.active_agent_orchestrator().drain_async_agent_worker(async_worker, runtime.agent_services())

        recovered = False
        for agent in agents:
            agent_lock = async_worker.lock_for(agent) if async_worker is not None else None
            runtime.active_agent_orchestrator().handle_agent(
                agent,
                runtime.agent_services(),
                agent_lock=agent_lock,
            )
            if runtime.state.status == "running":
                recovered = True
                break
        if recovered:
            if async_worker is not None:
                async_worker = runtime.active_agent_orchestrator().start_async_agent_worker(agents)
            runtime.event_log.emit(
                "runtime_recovered",
                "runtime restored from latest checkpoint",
                step=runtime.state.step,
            )
        return recovered, async_worker

    def _update_state(self, outputs: dict[str, Any]) -> float | None:
        runtime = self.runtime
        metric_values = outputs.get("metrics", {})
        runtime.state.metrics.update(metric_values)
        runtime.state.updated_metrics = frozenset(metric_values.keys())
        runtime.state.optimization.update(outputs.get("optimization", {}))
        runtime.state.representation.update(outputs.get("representation", {}))
        runtime.state.runtime.update(outputs.get("runtime", {}))
        runtime.state.data.update(outputs.get("data", {}))
        runtime.state.diagnostics.update(outputs.get("diagnostics", {}))
        return _finite_metric_value(runtime.state.metric(runtime.goal.primary_metric))

    def _track_best_metric(
        self,
        primary: float | None,
        best_metric: float | None,
        best_value: float | None,
    ) -> tuple[float | None, float | None]:
        primary = _finite_metric_value(primary)
        best_metric = _finite_metric_value(best_metric)
        best_value = _finite_metric_value(best_value)
        if primary is None:
            return best_metric, best_value
        runtime = self.runtime
        is_better = (
            best_value is None
            or (runtime.goal.direction == "min" and primary < best_value)
            or (runtime.goal.direction == "max" and primary > best_value)
        )
        if is_better:
            return primary, primary
        return best_metric, best_value

    def _emit_step(self, step: int, primary: float | None) -> None:
        runtime = self.runtime
        runtime.event_log.emit(
            "step",
            f"completed training step with {runtime.goal.primary_metric}={primary}",
            step=step,
            metrics=dict(runtime.state.metrics),
            optimization=dict(runtime.state.optimization),
            representation=dict(runtime.state.representation),
            runtime=dict(runtime.state.runtime),
            data=dict(runtime.state.data),
            diagnostics=dict(runtime.state.diagnostics),
        )

    def _handle_agents_after_step(
        self,
        agents: list[Any],
        async_worker: Any | None,
        step: int,
        goal_reached: bool,
    ) -> None:
        runtime = self.runtime
        should_submit_async = not goal_reached and step < runtime.goal.max_steps
        if async_worker is not None:
            runtime.active_agent_orchestrator().drain_async_agent_worker(async_worker, runtime.agent_services())
            if should_submit_async:
                runtime.active_agent_orchestrator().submit_async_agent_state(
                    async_worker,
                    runtime.agent_services(),
                    step,
                )
        else:
            runtime.active_agent_orchestrator().handle_agents_coordinated(agents, runtime.agent_services())
        runtime.active_rollback_guard().review(
            runtime.graph,
            runtime.state,
            runtime.goal,
            runtime.mutations,
            runtime.event_log,
        )

    def _finish_agents(self, agents: list[Any], async_worker: Any | None) -> None:
        runtime = self.runtime
        if async_worker is not None:
            cfg = runtime.async_agent_config
            async_worker.stop(wait=cfg.drain_on_shutdown if cfg is not None else True)
            runtime.active_agent_orchestrator().drain_async_agent_worker(async_worker, runtime.agent_services())
        else:
            runtime.active_agent_orchestrator().handle_agents_coordinated(agents, runtime.agent_services())

    def _maybe_fire_epoch_end(self, runtime: Any, step: int) -> None:
        """Update ``state.epoch`` and fire ``EPOCH_END`` at epoch boundaries.

        Epochs are opt-in via ``Goal.steps_per_epoch``. When disabled (the
        default) this is a no-op, preserving the purely step-based loop.
        """
        if not runtime.goal.is_epoch_boundary(step):
            return
        epoch = runtime.goal.epoch_for_step(step)
        if epoch is None:
            return
        runtime.state.epoch = epoch
        runtime.event_log.emit("epoch", "epoch boundary reached", step=step, epoch=epoch)
        self._fire_callbacks(runtime, CallbackHook.EPOCH_END, step=step)

    @staticmethod
    def _fire_callbacks(runtime: Any, hook: CallbackHook, *, step: int) -> None:
        callbacks: CallbackList | None = getattr(runtime, "callbacks", None)
        if callbacks is None or len(callbacks) == 0:
            return
        ctx = CallbackContext(
            state=runtime.state,
            graph=runtime.graph,
            event_log=runtime.event_log,
            step=step,
            hook=hook,
        )
        callbacks.fire(hook, ctx)
