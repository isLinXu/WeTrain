"""Compatibility re-export shim for wetrain.orchestration.agent_shared."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.agent_shared import (
    SHARED_SCHEMA_VERSION,
    AgentLifecycleSharedPayload,
    AgentSharedState,
    AgentSnapshot,
    GovernanceSharedPayload,
    HaltIntentSharedPayload,
    MemoryPriorSharedPayload,
    SharedAgentBus,
    SharedPublishRejection,
    SharedTopic,
    StageMachineSharedPayload,
    T,
    _ReadOnlySharedView,
    read_governance,
    read_halt_intent,
    read_memory_prior,
    read_stage_machine,
    validate_shared_payload,
)

__all__ = [
    "AgentLifecycleSharedPayload",
    "AgentSharedState",
    "AgentSnapshot",
    "GovernanceSharedPayload",
    "HaltIntentSharedPayload",
    "MemoryPriorSharedPayload",
    "SHARED_SCHEMA_VERSION",
    "SharedAgentBus",
    "SharedPublishRejection",
    "SharedTopic",
    "StageMachineSharedPayload",
    "T",
    "_ReadOnlySharedView",
    "read_governance",
    "read_halt_intent",
    "read_memory_prior",
    "read_stage_machine",
    "validate_shared_payload",
]

_warn_flat_shim_import("wetrain.agent_shared", "wetrain.orchestration.agent_shared")
del _warn_flat_shim_import
