"""WeTrain agent system — decomposed into focused sub-modules.

This package provides the full agent hierarchy:

- ``base``: AgentDecision, BaseAgent, AgentState, StatefulAgent
- ``training``: AdaptiveLRAgent, RecoveryAgent, ReportAgent, MemoryAgent
- ``modules``: FreezeModuleAgent, UnfreezeModuleAgent, InjectLoRAAgent, RemoveLoRAAgent
- ``strategy``: CurriculumAgent, HardSampleMiningAgent, SwitchOptimizerAgent, SchedulerGammaAgent
- ``stage_machine``: PolicyPhase, StageMachineAgent (multi-phase LR policy FSM)
- ``shared_aware``: SharedPhaseAwareLRAgent (consumes SharedAgentBus snapshots)
- ``prediction``: ExponentialSmoothingLRAgent
- ``gradient``: GradientClipAgent, GradientNoiseScaleAgent, MultivariateCovarianceAgent
- ``llm``: LLMAdvisorAgent
"""

from .base import AgentDecision, AgentState, BaseAgent, StatefulAgent
from .collapse_monitor import (
    CollapseMonitorConfig,
    CollapseReport,
    CollapseSpectralMonitor,
)
from .frozen_lr import FrozenLRAgent
from .gradient import GradientClipAgent, GradientNoiseScaleAgent, MultivariateCovarianceAgent
from .llm import LLMAdvisorAgent
from .modules import FreezeModuleAgent, InjectLoRAAgent, RemoveLoRAAgent, UnfreezeModuleAgent
from .neuro_symbolic import (
    AdvisorProposal,
    AsyncNeuroSymbolicAdvisor,
    SymbolicGatePolicy,
    VerifiedProposal,
)
from .policy import AgentPolicyAdapter
from .prediction import ExponentialSmoothingLRAgent
from .shared_aware import SharedPhaseAwareLRAgent
from .stage_machine import PolicyPhase, StageMachineAgent
from .strategy import CurriculumAgent, HardSampleMiningAgent, SchedulerGammaAgent, SwitchOptimizerAgent
from .training import AdaptiveLRAgent, MemoryAgent, RecoveryAgent, ReportAgent

__all__ = [
    "AdvisorProposal",
    "AgentDecision",
    "AgentPolicyAdapter",
    "AgentState",
    "AdaptiveLRAgent",
    "AsyncNeuroSymbolicAdvisor",
    "BaseAgent",
    "CollapseMonitorConfig",
    "CollapseReport",
    "CollapseSpectralMonitor",
    "CurriculumAgent",
    "ExponentialSmoothingLRAgent",
    "FreezeModuleAgent",
    "FrozenLRAgent",
    "GradientClipAgent",
    "GradientNoiseScaleAgent",
    "HardSampleMiningAgent",
    "InjectLoRAAgent",
    "LLMAdvisorAgent",
    "MemoryAgent",
    "MultivariateCovarianceAgent",
    "PolicyPhase",
    "RecoveryAgent",
    "RemoveLoRAAgent",
    "ReportAgent",
    "SchedulerGammaAgent",
    "SharedPhaseAwareLRAgent",
    "StageMachineAgent",
    "StatefulAgent",
    "SwitchOptimizerAgent",
    "SymbolicGatePolicy",
    "UnfreezeModuleAgent",
    "VerifiedProposal",
]
