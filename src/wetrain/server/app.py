"""WeTrain FastAPI server — REST API for remote training control."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from threading import RLock
from time import time
from typing import Any, TypeVar, cast

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wetrain import __version__
from wetrain.governance.supervisor import HumanSupervisor

from .events import EventStreamManager
from .models import (
    AgentTypeResponse,
    AutoTrainRequest,
    AutoTrainResponse,
    ErrorObservation,
    ErrorResult,
    ExperimentCreate,
    ExperimentSummary,
    FinishResult,
    HealthResponse,
    InterveneRequest,
    InterveneResponse,
    ReviewDecisionRequest,
    ReviewItemResponse,
    RSIResetResponse,
    SpecRunRequest,
    SpecRunResponse,
    StepObservation,
    StepResult,
)

_Result = TypeVar("_Result")

app = FastAPI(
    title="WeTrain Server",
    description="Agent-native training control plane API for managed and framework-owned loops.",
    version=__version__,
)

# In-memory experiment store (per-process). For multi-process, use Redis / DB.
_experiments: dict[str, Any] = {}
_experiment_step_locks: dict[str, asyncio.Lock] = {}
_experiment_store_lock = RLock()
_experiment_creation_reservations: set[str] = set()
_event_manager = EventStreamManager()
_training_run_slots = asyncio.Semaphore(1)


async def _run_training_in_thread(func: Callable[..., _Result], *args: Any) -> _Result:
    """Run one training job off-loop and serialize artifact/resource use per process."""
    async with _training_run_slots:
        # Starlette's worker helper keeps the event loop responsive and waits for
        # a running thread to finish if the request task is cancelled.
        return cast(_Result, await run_in_threadpool(func, *args))


async def _run_experiment_locked(experiment_name: str, operation: Callable[[Any], _Result]) -> _Result:
    """Run one synchronous bridge operation off-loop and serialize it per experiment."""
    bridge = _experiments.get(experiment_name)
    if bridge is None:
        raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_name}")
    lock = _experiment_step_locks.get(experiment_name)
    if lock is None:
        lock = asyncio.Lock()
        _experiment_step_locks[experiment_name] = lock
    async with lock:
        if _experiments.get(experiment_name) is not bridge:
            raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_name}")
        return await run_in_threadpool(operation, bridge)


# Optional shared-secret auth. When WETRAIN_API_KEY is set, every route except
# /health requires a matching X-API-Key header.
_API_KEY_ENV = "WETRAIN_API_KEY"
_PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


@app.middleware("http")
async def require_api_key(request: Request, call_next: Any) -> Any:
    expected = os.environ.get(_API_KEY_ENV)
    if expected and request.url.path not in _PUBLIC_PATHS:
        provided = request.headers.get("X-API-Key")
        if provided != expected:
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        version=__version__,
        experiments_active=len(_experiments),
    )


@app.get("/agent-types", response_model=list[AgentTypeResponse])
async def list_remote_agent_types() -> list[AgentTypeResponse]:
    """List built-in and server-registered Agent types accepted by REST."""
    from wetrain.server.agent_config import list_agent_types

    return [
        AgentTypeResponse(name=name, fields=list(fields))
        for name, fields in list_agent_types().items()
    ]


@app.post("/experiments", response_model=ExperimentSummary)
async def create_experiment(payload: ExperimentCreate) -> ExperimentSummary:
    """Create a new experiment bridge without blocking the event loop."""
    name = payload.experiment_name
    with _experiment_store_lock:
        if name in _experiments or name in _experiment_creation_reservations:
            raise HTTPException(status_code=409, detail=f"Experiment already exists: {name}")
        _experiment_creation_reservations.add(name)
    try:
        return await _build_experiment(payload)
    finally:
        with _experiment_store_lock:
            _experiment_creation_reservations.discard(name)


async def _build_experiment(payload: ExperimentCreate) -> ExperimentSummary:
    """Construct an experiment while its public name is reserved."""
    from wetrain.core.bridge import GenericTrainingBridge
    from wetrain.core.goal import Goal
    from wetrain.core.graph import Graph
    from wetrain.core.state import StateHistoryConfig
    from wetrain.governance import InterventionPolicy
    from wetrain.governance.rollback import RollbackPolicy
    from wetrain.orchestration.coordination import (
        CoordinationStrategy,
        DeferLowPriorityStrategy,
        MergeSameActionStrategy,
        PriorityWinsStrategy,
        RuntimeAgentCoordinator,
    )
    from wetrain.server.agent_config import build_agents

    goal = Goal(**payload.goal)
    agent_coordinator = None
    if payload.coordination is not None:
        config = payload.coordination
        strategy: CoordinationStrategy
        if config.strategy == "priority_wins":
            if config.min_priority is not None:
                raise HTTPException(status_code=422, detail="min_priority is only valid for defer_low_priority")
            strategy = PriorityWinsStrategy()
        elif config.strategy == "merge_same_action":
            if config.min_priority is not None:
                raise HTTPException(status_code=422, detail="min_priority is only valid for defer_low_priority")
            strategy = MergeSameActionStrategy()
        else:
            strategy = DeferLowPriorityStrategy(
                min_priority=0.5 if config.min_priority is None else config.min_priority
            )
        try:
            agent_coordinator = RuntimeAgentCoordinator(strategy=strategy)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"invalid coordination configuration: {exc}") from exc

    try:
        agents = await run_in_threadpool(build_agents, payload.agents, goal)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    bridge = (
        GenericTrainingBridge(
            experiment_name=payload.experiment_name,
            graph=Graph(),
            goal=goal,
            agent_coordinator=agent_coordinator,
        )
        if agent_coordinator is not None
        else GenericTrainingBridge(
            experiment_name=payload.experiment_name,
            graph=Graph(),
            goal=goal,
        )
    )
    bridge.agents = agents

    # Wire optional features
    if payload.interventions is not None:
        policy_type = payload.interventions.get("type", "learning_rate")
        if policy_type == "learning_rate":
            bridge.intervention_policy = InterventionPolicy.learning_rate(
                max_calls=payload.interventions.get("max_calls", 10),
                cooldown_steps=payload.interventions.get("cooldown_steps", 5),
                min_lr=payload.interventions.get("min_lr", 1e-6),
                max_lr=payload.interventions.get("max_lr", 0.2),
                max_relative_change=payload.interventions.get("max_relative_change"),
            )

    if payload.rollback is not None:
        bridge.rollback_policy = RollbackPolicy(
            monitor_metric=payload.rollback.get("monitor_metric", goal.primary_metric),
            window_steps=payload.rollback.get("window_steps", 5),
            max_regression=payload.rollback.get("max_regression", 0.1),
            persist_watch=bool(payload.rollback.get("persist_watch", False)),
            magnitude_guard_factor=payload.rollback.get("magnitude_guard_factor", 10.0),
        )

    if payload.state_history is not None:
        bridge.state_history_config = StateHistoryConfig(
            max_points=payload.state_history.get("max_points", 200),
        )
        bridge.state.history_config = bridge.state_history_config

    if payload.supervisor is not None:
        supervisor = HumanSupervisor(
            auto_approve=payload.supervisor.auto_approve,
            review_timeout_seconds=payload.supervisor.review_timeout_seconds,
        )
        bridge.supervisor = supervisor
        bridge.agent_orchestrator.supervisor = supervisor

    with _experiment_store_lock:
        if payload.experiment_name in _experiments:
            raise HTTPException(status_code=409, detail=f"Experiment already exists: {payload.experiment_name}")
        _experiments[payload.experiment_name] = bridge
    return ExperimentSummary(
        experiment_name=payload.experiment_name,
        step=0,
        status="initialized",
        primary_metric=goal.primary_metric,
    )


@app.post("/experiments/{experiment_name}/steps", response_model=StepResult)
async def observe_step(experiment_name: str, payload: StepObservation) -> StepResult:
    """Report a training step to an experiment."""

    def observe(bridge: Any) -> StepResult:
        result = bridge.observe_step(
            step=payload.step,
            epoch=payload.epoch,
            metrics=payload.metrics,
            optimization=payload.optimization,
            representation=payload.representation,
            runtime=payload.runtime,
            data=payload.data,
            diagnostics=payload.diagnostics,
            status=payload.status,
        )
        return StepResult.from_bridge(result)

    result = await _run_experiment_locked(experiment_name, observe)
    asyncio.create_task(_event_manager.emit(experiment_name, "step", {"step": result.step, "status": result.status}))
    return result


@app.post("/experiments/{experiment_name}/errors", response_model=ErrorResult)
async def observe_error(experiment_name: str, payload: ErrorObservation) -> ErrorResult:
    """Report an error to an experiment."""

    def observe(bridge: Any) -> ErrorResult:
        recovered = bridge.observe_error(
            Exception(payload.exception),
            step=payload.step,
            can_recover=payload.can_recover,
        )
        return ErrorResult(recovered=recovered, step=bridge.state.step, status=bridge.state.status)

    result = await _run_experiment_locked(experiment_name, observe)
    asyncio.create_task(
        _event_manager.emit(
            experiment_name,
            "error",
            {"step": payload.step or result.step, "recovered": result.recovered},
        )
    )
    return result


@app.post("/experiments/{experiment_name}/finish", response_model=FinishResult)
async def finish_experiment(experiment_name: str) -> FinishResult:
    """Finish an experiment and return final result."""

    def finish(bridge: Any) -> FinishResult:
        return FinishResult.from_runtime(bridge.finish())

    result = await _run_experiment_locked(experiment_name, finish)
    asyncio.create_task(_event_manager.emit(experiment_name, "finish", {"step": result.step, "status": result.status}))
    return result


@app.get("/experiments/{experiment_name}", response_model=ExperimentSummary)
async def get_experiment(experiment_name: str) -> ExperimentSummary:
    """Get current experiment summary."""

    def summarize(bridge: Any) -> ExperimentSummary:
        return ExperimentSummary(
            experiment_name=experiment_name,
            step=bridge.state.step,
            status=bridge.state.status,
            primary_metric=bridge.goal.primary_metric,
            best_metric=bridge.state.best_metric,
            goal_reached=bridge.goal.reached(bridge.state.best_metric)
            if bridge.state.best_metric is not None else False,
            max_steps_reached=bridge.state.step >= bridge.goal.max_steps,
        )

    return await _run_experiment_locked(experiment_name, summarize)


@app.delete("/experiments/{experiment_name}")
async def delete_experiment(experiment_name: str) -> JSONResponse:
    """Delete an experiment from the active store."""
    bridge = _experiments.get(experiment_name)
    if bridge is None:
        raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_name}")
    step_lock = _experiment_step_locks.get(experiment_name)
    if step_lock is None:
        step_lock = asyncio.Lock()
        _experiment_step_locks[experiment_name] = step_lock
    async with step_lock:
        with _experiment_store_lock:
            if _experiments.get(experiment_name) is not bridge:
                raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_name}")
            del _experiments[experiment_name]
            _experiment_step_locks.pop(experiment_name, None)
    return JSONResponse(content={"deleted": True, "experiment_name": experiment_name})


class _RemoteInterventionAgent:
    name = "remote-operator"
    supported_actions = {
        "adjust_learning_rate", "set_learning_rate", "adjust_max_grad_norm",
        "adjust_kl_coefficient", "adjust_entropy_coefficient", "stop_training",
    }

    def __init__(self) -> None:
        self.applied_value: Any = None

    def apply(self, graph: Any, mutations: Any, decision: Any) -> None:
        action = decision.action
        if action in {"adjust_learning_rate", "set_learning_rate"}:
            mutations.set_learning_rate(float(decision.payload["learning_rate"]))
            self.applied_value = mutations.state.learning_rate
        elif action == "stop_training":
            mutations.request_stop(decision.reason, status="stopped_by_operator")
            self.applied_value = True
        else:
            field = action.removeprefix("adjust_")
            self.applied_value = getattr(mutations, f"set_{field}")(float(decision.payload[field]))


@app.post("/experiments/{experiment_name}/intervene", response_model=InterveneResponse)
async def intervene_experiment(experiment_name: str, payload: InterveneRequest) -> InterveneResponse:
    """Apply a governed remote intervention onto a running experiment bridge."""

    def apply(bridge: Any) -> tuple[InterveneResponse, dict[str, Any] | None]:
        from wetrain.agents import AgentDecision

        decision = AgentDecision(action=payload.action, reason=payload.reason, payload=dict(payload.payload))
        agent = _RemoteInterventionAgent()
        if payload.action not in agent.supported_actions:
            raise HTTPException(status_code=400, detail=f"Unsupported remote intervention action: {payload.action}")
        allowed = bridge.active_agent_orchestrator().apply_agent_decision(agent, decision, bridge.agent_services())
        if not allowed:
            return InterveneResponse(
                allowed=False,
                action=payload.action,
                reason=str(bridge.state.diagnostics.get("intervention_blocked_reason", "intervention blocked or failed")),
                step=bridge.state.step,
            ), None
        applied_value = agent.applied_value
        bridge.event_log.emit(
            "remote_intervention",
            f"remote intervention {payload.action}: {payload.reason}",
            step=bridge.state.step,
            action=payload.action,
            value=applied_value,
        )
        return InterveneResponse(
            allowed=True,
            action=payload.action,
            reason="intervention applied",
            applied_value=applied_value,
            step=bridge.state.step,
        ), {"step": bridge.state.step, "action": payload.action, "value": applied_value}

    response, event_payload = await _run_experiment_locked(experiment_name, apply)
    if event_payload is not None:
        asyncio.create_task(_event_manager.emit(experiment_name, "intervention", event_payload))
    return response


@app.post("/experiments/{experiment_name}/rsi/reset", response_model=RSIResetResponse)
async def reset_experiment_rsi(experiment_name: str) -> RSIResetResponse:
    """Re-arm an RSI safety guard latch on a running experiment."""

    def reset(bridge: Any) -> RSIResetResponse:
        guard = getattr(bridge, "rsi_safety_guard", None) or getattr(bridge.rollback_guard, "safety_guard", None)
        if guard is not None:
            guard.reset()
        bridge.state.diagnostics.pop("rsi_safety", None)
        return RSIResetResponse(
            experiment_name=experiment_name,
            reset=True,
            blocked=bool(guard.blocked) if guard is not None else False,
        )

    return await _run_experiment_locked(experiment_name, reset)


@app.get("/experiments/{experiment_name}/reviews", response_model=list[ReviewItemResponse])
async def list_experiment_reviews(experiment_name: str) -> list[ReviewItemResponse]:
    """List pending supervisor review requests for an experiment."""

    def list_reviews(bridge: Any) -> list[ReviewItemResponse]:
        sup = getattr(bridge, "supervisor", None) or getattr(bridge.agent_orchestrator, "supervisor", None)
        if sup is None or not hasattr(sup, "pending_reviews"):
            return []
        _expire_reviews(bridge, sup, now=time())
        return [
            ReviewItemResponse(
                id=req.id,
                agent_name=req.agent_name,
                agent_ref=getattr(req, "agent_ref", None),
                contributing_agents=list(getattr(req, "contributing_agents", ())),
                action=req.action,
                reason=req.reason,
                payload=dict(req.payload),
                step=req.step,
                status=req.status,
                execution_path=list(req.execution_path),
                timeline_id=req.timeline_id, observed_step=req.observed_step,
                expires_at=getattr(req, "expires_at", None),
            )
            for req in sup.pending_reviews.values()
        ]

    return await _run_experiment_locked(experiment_name, list_reviews)


def _expire_reviews(
    bridge: Any,
    supervisor: Any,
    *,
    now: float,
    review_id: str | None = None,
) -> list[Any]:
    """Expire timed-out in-memory reviews and leave an audit event."""
    if not isinstance(supervisor, HumanSupervisor):
        return []
    expired = supervisor.expire_pending(now=now, review_id=review_id)
    for request in expired:
        bridge.event_log.emit(
            "review_expired",
            f"review {request.id} expired before approval",
            step=bridge.state.step,
            review_id=request.id,
            action=request.action,
            requested_step=request.step,
            observed_step=request.observed_step,
            expires_at=request.expires_at,
        )
    return expired


@app.post("/experiments/{experiment_name}/reviews/{review_id}", response_model=ReviewItemResponse)
async def resolve_experiment_review(
    experiment_name: str,
    review_id: str,
    payload: ReviewDecisionRequest,
) -> ReviewItemResponse:
    """Approve or reject a pending supervisor review request and optionally apply it."""

    def resolve(bridge: Any) -> ReviewItemResponse:
        sup = getattr(bridge, "supervisor", None) or getattr(bridge.agent_orchestrator, "supervisor", None)
        if sup is None or not hasattr(sup, "resolve"):
            raise HTTPException(status_code=404, detail=f"Review not found: {review_id}")
        decision_time = time()
        expired = _expire_reviews(bridge, sup, now=decision_time, review_id=review_id)
        if expired or (isinstance(sup, HumanSupervisor) and sup.is_expired(review_id)):
            raise HTTPException(status_code=410, detail=f"Review expired: {review_id}")
        req = sup.pending_reviews.get(review_id)
        if req is None:
            raise HTTPException(status_code=404, detail=f"Review not found: {review_id}")
        if payload.approved:
            from wetrain.agents import AgentDecision

            if getattr(req, "agent_ref", None) is not None:
                resolve_agent = getattr(sup, "agent_for_review", None)
                agent = resolve_agent(review_id) if callable(resolve_agent) else None
                if agent is None or not any(item is agent for item in (getattr(bridge, "agents", ()) or ())):
                    raise HTTPException(
                        status_code=409,
                        detail="Reviewed Agent instance is no longer available",
                    )
            else:
                candidates = [
                    item for item in (getattr(bridge, "agents", ()) or ())
                    if getattr(item, "name", None) == req.agent_name
                ]
                if len(candidates) > 1:
                    raise HTTPException(
                        status_code=409,
                        detail="Reviewed Agent name is ambiguous; refusing to apply the intervention",
                    )
                agent = candidates[0] if candidates else None
                if agent is not None and isinstance(sup, HumanSupervisor):
                    sup.bind_review_agent(req, agent)
            if agent is None:
                if req.execution_path:
                    raise HTTPException(status_code=409, detail="Reviewed composite agent is no longer available")
                agent = _RemoteInterventionAgent()
                if req.action not in agent.supported_actions:
                    raise HTTPException(status_code=400, detail=f"Unsupported reviewed action: {req.action}")
            allowed = bridge.active_agent_orchestrator().apply_agent_decision(
                agent, AgentDecision(req.action, req.reason, dict(req.payload), execution_path=req.execution_path),
                bridge.agent_services(), approved_by_human=True,
                observed_step=req.observed_step, observed_timeline_id=req.timeline_id,
                contributing_agents=tuple(getattr(req, "contributing_agents", ())),
            )
            if not allowed:
                raise HTTPException(status_code=409, detail="Approved intervention blocked by current policy or failed")
        if isinstance(sup, HumanSupervisor):
            sup.resolve(review_id, approved=payload.approved, now=decision_time)
        else:
            sup.resolve(review_id, approved=payload.approved)
        bridge.event_log.emit(
            "remote_review_resolved",
            f"review {review_id} {'approved' if payload.approved else 'rejected'}: {payload.reason}",
            step=bridge.state.step,
            review_id=review_id,
            approved=payload.approved,
            action=req.action,
            agent_name=req.agent_name,
            agent_ref=getattr(req, "agent_ref", None),
            contributing_agents=list(getattr(req, "contributing_agents", ())),
        )
        return ReviewItemResponse(
            id=req.id,
            agent_name=req.agent_name,
            agent_ref=getattr(req, "agent_ref", None),
            contributing_agents=list(getattr(req, "contributing_agents", ())),
            action=req.action,
            reason=req.reason,
            payload=dict(req.payload),
            step=req.step,
            status=req.status,
            execution_path=list(req.execution_path),
            timeline_id=req.timeline_id, observed_step=req.observed_step,
            expires_at=getattr(req, "expires_at", None),
        )

    return await _run_experiment_locked(experiment_name, resolve)


@app.post("/autotrain", response_model=AutoTrainResponse)
async def run_autotrain(payload: AutoTrainRequest) -> AutoTrainResponse:
    """Run a one-click AutoTrain sweep."""
    return await _run_training_in_thread(_run_autotrain_sync, payload)


def _run_autotrain_sync(payload: AutoTrainRequest) -> AutoTrainResponse:
    """Validate and run AutoTrain outside the server event loop."""
    from wetrain.autotrain import resolve_torch_device, run_torch_autotrain
    from wetrain.ops.spec_runner import (
        build_dataloader_from_spec,
        build_loss_from_spec,
        build_model_from_spec,
        build_optimizer_from_parameters,
        build_scheduler_from_spec,
    )

    try:
        config = payload.to_torch_auto_train_config()
        spec = payload.to_torch_execution_spec()
        if (
            spec.execution.backend != "torch"
            or spec.execution.world_size != 1
            or spec.execution.mode not in {"single", "local"}
        ):
            raise ValueError("/autotrain currently supports single-process execution only.")
        if spec.scheduler is not None:
            if payload.warmup_steps > 0 or payload.gradient_max_norm is not None:
                raise ValueError(
                    "scheduler_spec cannot be combined with warmup_steps or gradient_max_norm; "
                    "the scheduler owns the learning-rate schedule."
                )
            # The REST defaults otherwise attach AdaptiveLRAgent, which would
            # compete with a native scheduler for optimizer learning rates.
            config.adaptive_lr_patience = None
        # Validate supported component types and constructor arguments before the
        # research loop so malformed requests return a client error, not a
        # successful HTTP response containing only failed candidates.
        preview_model = build_model_from_spec(spec)
        build_dataloader_from_spec(spec, execution=spec.execution)
        build_loss_from_spec(spec)
        preview_optimizer = build_optimizer_from_parameters(
            spec.optimizer,
            preview_model.parameters(),
            overrides={"lr": float(payload.candidate_learning_rates[0])},
        )
        if spec.scheduler is not None:
            build_scheduler_from_spec(spec, preview_optimizer)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid AutoTrain spec: {exc}") from exc

    config.device = resolve_torch_device(config.device)

    def model_factory() -> Any:
        return build_model_from_spec(spec)

    def dataloader_factory() -> Any:
        return build_dataloader_from_spec(spec, execution=spec.execution)

    def loss_factory() -> Any:
        return build_loss_from_spec(spec)

    def optimizer_factory(params: Any, lr: float) -> Any:
        return build_optimizer_from_parameters(spec.optimizer, params, overrides={"lr": lr})

    def scheduler_factory(optimizer: Any) -> Any:
        return build_scheduler_from_spec(spec, optimizer)

    result = run_torch_autotrain(
        model_factory=model_factory,
        dataloader_factory=dataloader_factory,
        loss_factory=loss_factory,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory if spec.scheduler is not None else None,
        execution=spec.execution,
        config=config,
    )
    return AutoTrainResponse(
        device=result.device,
        best_run=result.best_run.to_dict() if result.best_run else None,
        report=result.report.to_dict(),
        runtime_results={
            k: v.state.to_dict() for k, v in result.runtime_results.items()
        },
    )


@app.post("/spec/run", response_model=SpecRunResponse)
async def run_spec_endpoint(payload: SpecRunRequest) -> SpecRunResponse:
    """Run a TorchExecutionSpec JSON directly."""
    return await _run_training_in_thread(_run_spec_sync, payload)


def _run_spec_sync(payload: SpecRunRequest) -> SpecRunResponse:
    """Parse and run an execution spec outside the server event loop."""
    from wetrain.ops.spec_runner import run_spec
    from wetrain.ops.specs import TorchExecutionSpec

    spec = TorchExecutionSpec.from_dict(payload.spec)
    result = run_spec(spec)
    return SpecRunResponse.from_runtime(result)


@app.websocket("/ws/experiments/{experiment_name}")
async def experiment_websocket(websocket: WebSocket, experiment_name: str) -> None:
    """WebSocket endpoint for real-time experiment events."""
    expected = os.environ.get(_API_KEY_ENV)
    if expected:
        provided = websocket.query_params.get("api_key") or websocket.headers.get("x-api-key")
        if provided != expected:
            await websocket.close(code=1008, reason="Unauthorized")
            return
    await _event_manager.connect(websocket, experiment_name)
