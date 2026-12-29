"""WeTrain stability testing — decomposed into focused sub-modules.

- ``config``: SoakTestConfig, EffectivenessConfig, ValidationSuiteConfig
- ``reports``: SoakTestCheck, SoakTestReport, AgentEffectivenessReport, ValidationSuiteReport
- ``soak``: run_synthetic_bridge_soak, run_workload_bridge_soak, build_soak_report
- ``effectiveness``: run_adaptive_lr_effectiveness_check
- ``validation``: run_bridge_validation_suite
- ``helpers``: internal utility functions
"""

from .config import EffectivenessConfig, SoakTestConfig, ValidationSuiteConfig
from .effectiveness import run_adaptive_lr_effectiveness_check
from .reports import (
    AgentEffectivenessReport,
    EffectivenessTrialReport,
    SoakTestCheck,
    SoakTestReport,
    ValidationSuiteReport,
    WorkloadStepContext,
)
from .soak import WorkloadStepFn, run_synthetic_bridge_soak, run_workload_bridge_soak
from .validation import run_bridge_validation_suite

__all__ = [
    "AgentEffectivenessReport",
    "EffectivenessConfig",
    "EffectivenessTrialReport",
    "SoakTestCheck",
    "SoakTestConfig",
    "SoakTestReport",
    "ValidationSuiteConfig",
    "ValidationSuiteReport",
    "WorkloadStepContext",
    "WorkloadStepFn",
    "run_adaptive_lr_effectiveness_check",
    "run_bridge_validation_suite",
    "run_synthetic_bridge_soak",
    "run_workload_bridge_soak",
]
