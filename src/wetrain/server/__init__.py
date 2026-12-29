"""WeTrain server package — FastAPI REST API for remote training control."""

from __future__ import annotations

from .agent_config import list_agent_types, register_agent_factory, unregister_agent_factory
from .app import app
from .events import EventStreamManager
from .models import (
    AgentTypeResponse,
    AutoTrainRequest,
    AutoTrainResponse,
    CoordinationConfig,
    ErrorObservation,
    ErrorResult,
    ExperimentCreate,
    ExperimentSummary,
    FinishResult,
    HealthResponse,
    SpecRunRequest,
    SpecRunResponse,
    StepObservation,
    StepResult,
)

__all__ = [
    "app",
    "register_agent_factory",
    "unregister_agent_factory",
    "list_agent_types",
    "AgentTypeResponse",
    "EventStreamManager",
    "AutoTrainRequest",
    "AutoTrainResponse",
    "CoordinationConfig",
    "ErrorObservation",
    "ErrorResult",
    "ExperimentCreate",
    "ExperimentSummary",
    "FinishResult",
    "HealthResponse",
    "SpecRunRequest",
    "SpecRunResponse",
    "StepObservation",
    "StepResult",
]
