"""Agent orchestration, multi-agent coordination, async workers, planning, and LLM advisors."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .action_registry import ActionRegistry, ActionSpec
    from .agent_orchestrator import AgentOrchestrator, AgentRuntimeServices, OrchestratorContext
    from .agent_shared import AgentSnapshot, SharedAgentBus, SharedTopic
    from .async_agent import AsyncAgentConfig, AsyncAgentWorker
    from .coordination import RuntimeAgentCoordinator, RuntimeBlackboard
    from .planner import AgentPlanner
    from .rl_loop import ActionMapping, RewardFunction, RLTrainingLoop
    from .rlvr_curriculum import ProblemDifficultyState, RLVRCurriculumController, RolloutPlan
    from .rlvr_trust_region import AdaptiveKLLRController, TrustRegionConfig, TrustRegionDecision

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentOrchestrator": (".agent_orchestrator", "AgentOrchestrator"),
    "AgentRuntimeServices": (".agent_orchestrator", "AgentRuntimeServices"),
    "OrchestratorContext": (".agent_orchestrator", "OrchestratorContext"),
    "AgentSnapshot": (".agent_shared", "AgentSnapshot"),
    "SharedAgentBus": (".agent_shared", "SharedAgentBus"),
    "SharedTopic": (".agent_shared", "SharedTopic"),
    "AsyncAgentConfig": (".async_agent", "AsyncAgentConfig"),
    "AsyncAgentWorker": (".async_agent", "AsyncAgentWorker"),
    "RuntimeAgentCoordinator": (".coordination", "RuntimeAgentCoordinator"),
    "RuntimeBlackboard": (".coordination", "RuntimeBlackboard"),
    "AgentPlanner": (".planner", "AgentPlanner"),
    "ActionRegistry": (".action_registry", "ActionRegistry"),
    "ActionSpec": (".action_registry", "ActionSpec"),
    "ActionMapping": (".rl_loop", "ActionMapping"),
    "RewardFunction": (".rl_loop", "RewardFunction"),
    "RLTrainingLoop": (".rl_loop", "RLTrainingLoop"),
    "ProblemDifficultyState": (".rlvr_curriculum", "ProblemDifficultyState"),
    "RLVRCurriculumController": (".rlvr_curriculum", "RLVRCurriculumController"),
    "RolloutPlan": (".rlvr_curriculum", "RolloutPlan"),
    "AdaptiveKLLRController": (".rlvr_trust_region", "AdaptiveKLLRController"),
    "TrustRegionConfig": (".rlvr_trust_region", "TrustRegionConfig"),
    "TrustRegionDecision": (".rlvr_trust_region", "TrustRegionDecision"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(import_module(mod_name, __name__), attr)
    globals()[name] = value
    return value
