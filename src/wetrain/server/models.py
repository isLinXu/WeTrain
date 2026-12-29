"""FastAPI server models for WeTrain remote training API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field, StrictFloat, StrictInt

if TYPE_CHECKING:
    from wetrain.ops.specs import TorchExecutionSpec


class StepObservation(BaseModel):
    """Request body for observing a single training step."""

    step: int
    epoch: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    optimization: dict[str, Any] = Field(default_factory=dict)
    representation: dict[str, Any] = Field(default_factory=dict)
    runtime: dict[str, Any] = Field(default_factory=dict)
    data: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    status: str = "running"


class StepResult(BaseModel):
    """Response after observing a training step."""

    step: int
    status: str
    primary_metric: float | None = None
    goal_reached: bool = False
    max_steps_reached: bool = False
    should_stop: bool = False
    events: list[dict[str, Any]] = Field(default_factory=list)
    last_mutation: dict[str, Any] | None = None
    state: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_bridge(cls, result: Any) -> "StepResult":
        from wetrain.core.bridge import BridgeStepResult
        from wetrain.governance.mutation_handler import MutationResult

        assert isinstance(result, BridgeStepResult)
        mutation = None
        if result.last_mutation is not None and isinstance(result.last_mutation, MutationResult):
            mutation = {
                "action": result.last_mutation.action,
                "affected_fields": list(result.last_mutation.affected_fields),
                "value": result.last_mutation.value,
            }
        return cls(
            step=result.state.step,
            status=result.state.status,
            primary_metric=result.primary_metric,
            goal_reached=result.goal_reached,
            max_steps_reached=result.max_steps_reached,
            should_stop=result.should_stop,
            events=[{"category": e.kind, "message": e.message, "step": e.step} for e in result.events],
            last_mutation=mutation,
            state=result.state.to_dict(),
        )


class ErrorObservation(BaseModel):
    """Request body for reporting an error."""

    exception: str
    step: int | None = None
    can_recover: bool | None = None


class ErrorResult(BaseModel):
    """Response after reporting an error."""

    recovered: bool
    step: int
    status: str


class FinishResult(BaseModel):
    """Response after finishing a bridge run."""

    status: str
    step: int
    best_metric: float | None = None
    state: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_runtime(cls, result: Any) -> "FinishResult":
        return cls(
            status=result.state.status,
            step=result.state.step,
            best_metric=result.state.best_metric,
            state=result.state.to_dict(),
        )


class SupervisorConfig(BaseModel):
    """Optional human-review policy for a remotely controlled experiment."""

    auto_approve: set[str] | None = None
    review_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class CoordinationConfig(BaseModel):
    """Allowlisted multi-Agent arbitration options for REST experiments."""

    strategy: Literal["priority_wins", "merge_same_action", "defer_low_priority"] = "priority_wins"
    min_priority: StrictFloat | StrictInt | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    if hasattr(BaseModel, "model_fields"):
        model_config: ClassVar[dict[str, Any]] = {"extra": "forbid"}  # type: ignore[assignment]
    else:

        class Config:
            extra = "forbid"


class ExperimentCreate(BaseModel):
    """Request body for creating a new experiment via API."""

    experiment_name: str
    goal: dict[str, Any]
    agents: list[dict[str, Any]] = Field(default_factory=list)
    interventions: dict[str, Any] | None = None
    rollback: dict[str, Any] | None = None
    state_history: dict[str, Any] | None = None
    supervisor: SupervisorConfig | None = None
    coordination: CoordinationConfig | None = None


class ExperimentSummary(BaseModel):
    """Summary of an active experiment."""

    experiment_name: str
    step: int
    status: str
    primary_metric: str
    best_metric: float | None = None
    goal_reached: bool = False
    max_steps_reached: bool = False


class AgentTypeResponse(BaseModel):
    """A REST-configurable Agent and its accepted JSON options."""

    name: str
    fields: list[str] = Field(default_factory=list)


class AutoTrainRequest(BaseModel):
    """Request body for one-click AutoTrain."""

    name: str = "autotrain"
    primary_metric: str = "loss"
    direction: str = "min"
    target: float | None = None
    seed: int = 0
    max_steps: int = 20
    candidate_learning_rates: list[float] = Field(default_factory=lambda: [0.1, 0.03, 0.01])
    max_rounds: int = 1
    device: str = "auto"
    warmup_steps: int = 0
    gradient_max_norm: float | None = None
    early_stopping_patience: int | None = None
    model_spec: dict[str, Any]
    dataset_spec: dict[str, Any]
    optimizer_spec: dict[str, Any]
    loss_spec: dict[str, Any]
    scheduler_spec: dict[str, Any] | None = None
    execution_spec: dict[str, Any] | None = None

    def to_torch_execution_spec(self) -> TorchExecutionSpec:
        """Build the validated execution spec shared by AutoTrain factories."""
        from wetrain.ops.specs import TorchExecutionSpec

        return TorchExecutionSpec.from_dict(
            {
                "experiment_name": self.name,
                "goal": {
                    "primary_metric": self.primary_metric,
                    "direction": self.direction,
                    "target": self.target,
                    "max_steps": self.max_steps,
                },
                "model": self.model_spec,
                "optimizer": self.optimizer_spec,
                "loss": self.loss_spec,
                "dataset": self.dataset_spec,
                "scheduler": self.scheduler_spec,
                "execution": self.execution_spec or {},
                "runtime": {"device": self.device},
            }
        )

    def to_torch_auto_train_config(self) -> Any:
        from wetrain.autotrain import TorchAutoTrainConfig

        return TorchAutoTrainConfig(
            name=self.name,
            primary_metric=self.primary_metric,
            direction=self.direction,
            target=self.target,
            seed=self.seed,
            max_steps=self.max_steps,
            candidate_learning_rates=self.candidate_learning_rates,
            max_rounds=self.max_rounds,
            device=self.device,
            warmup_steps=self.warmup_steps,
            gradient_max_norm=self.gradient_max_norm,
            early_stopping_patience=self.early_stopping_patience,
        )


class AutoTrainResponse(BaseModel):
    """Response from one-click AutoTrain."""

    device: str
    best_run: dict[str, Any] | None = None
    report: dict[str, Any] = Field(default_factory=dict)
    runtime_results: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SpecRunRequest(BaseModel):
    """Request body for running a torch execution spec."""

    spec: dict[str, Any]


class SpecRunResponse(BaseModel):
    """Response from running a spec."""

    status: str
    step: int
    best_metric: float | None = None
    state: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_runtime(cls, result: Any) -> "SpecRunResponse":
        return cls(
            status=result.state.status,
            step=result.state.step,
            best_metric=result.state.best_metric,
            state=result.state.to_dict(),
        )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str
    experiments_active: int = 0


class InterveneRequest(BaseModel):
    """Request body for live remote intervention on a running experiment."""

    action: str = "adjust_learning_rate"
    reason: str = "remote operator intervention"
    payload: dict[str, Any] = Field(default_factory=dict)


class InterveneResponse(BaseModel):
    """Response after attempting a live intervention."""

    allowed: bool
    action: str
    reason: str
    applied_value: Any = None
    step: int


class RSIResetResponse(BaseModel):
    """Response after resetting an RSI safety latch."""

    experiment_name: str
    reset: bool
    blocked: bool


class ReviewDecisionRequest(BaseModel):
    """Request body for approving or rejecting a pending supervisor review."""

    approved: bool
    reason: str = "remote supervisor review"


class ReviewItemResponse(BaseModel):
    """Representation of a supervisor review item."""

    execution_path: list[int] = Field(default_factory=list)
    contributing_agents: list[str] = Field(default_factory=list)
    id: str
    agent_name: str
    agent_ref: str | None = None
    action: str
    reason: str
    payload: dict[str, Any] = Field(default_factory=dict)
    step: int = 0
    status: str = "pending"
    timeline_id: str | None = None
    observed_step: int | None = None
    expires_at: float | None = None
