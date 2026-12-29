"""Shared runtime field factory for Runtime and GenericTrainingBridge.

Reduces ~20 duplicated field declarations by providing a single
``runtime_field_defaults()`` function that returns the common field
definitions. Both Runtime and GenericTrainingBridge call this factory
in their __post_init__ to initialize derived fields consistently.

This approach preserves backward compatibility (all fields remain
directly accessible on Runtime/Bridge instances) while eliminating
the duplication of initialization logic.
"""

from __future__ import annotations

from typing import Any

from ..governance.mutation_handler import MutationHandler
from ..governance.rollback_guard import RollbackGuard
from ..orchestration.agent_orchestrator import AgentOrchestrator
from ..orchestration.agent_shared import SharedAgentBus


def init_runtime_derived_fields(obj: Any) -> None:
    """Initialize derived fields on a Runtime or GenericTrainingBridge instance.

    Both Runtime and GenericTrainingBridge share the same initialization
    logic for mutation_handler, rollback_guard, and agent_orchestrator.
    This function centralizes that logic to avoid duplication.

    Args:
        obj: A Runtime or GenericTrainingBridge instance with the
             following attributes: graph, state, backend, rollback_policy,
             pending_rollbacks, agent_coordinator, blackboard, supervisor,
             intervention_policy, intervention_tracker.
    """
    obj.mutation_handler = MutationHandler(obj.graph, obj.state, obj.backend)
    obj.mutation_handler.recovery_check = obj._require_checkpoint_recovery
    obj.rollback_guard = RollbackGuard(
        policy=obj.rollback_policy,
        pending=obj.pending_rollbacks,
        safety_guard=getattr(obj, "rsi_safety_guard", None),
    )
    shared_bus = getattr(obj, "shared_bus", None)
    if shared_bus is None:
        shared_bus = SharedAgentBus()
        obj.shared_bus = shared_bus
    obj.agent_orchestrator = AgentOrchestrator(
        coordinator=obj.agent_coordinator,
        blackboard=obj.blackboard,
        shared_bus=shared_bus,
        supervisor=obj.supervisor,
        intervention_policy=obj.intervention_policy,
        intervention_tracker=obj.intervention_tracker,
        async_config=getattr(obj, "async_agent_config", None),
    )
