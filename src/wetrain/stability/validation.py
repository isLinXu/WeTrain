"""Bridge validation suite runner."""

from __future__ import annotations

from .config import EffectivenessConfig, SoakTestConfig, ValidationSuiteConfig
from .effectiveness import run_adaptive_lr_effectiveness_check
from .reports import SoakTestCheck, ValidationSuiteReport
from .soak import run_synthetic_bridge_soak


def run_bridge_validation_suite(config: ValidationSuiteConfig | None = None) -> ValidationSuiteReport:
    """Run a batch of bridge validation checks for integration confidence."""

    config = config or ValidationSuiteConfig()
    smoke = run_synthetic_bridge_soak(
        SoakTestConfig(
            name=f"{config.name}-smoke",
            steps=config.smoke_steps,
            artifact_dir=config.artifact_dir,
            event_max_events=config.event_max_events,
            history_max_points=config.history_max_points,
        )
    )
    retention = run_synthetic_bridge_soak(
        SoakTestConfig(
            name=f"{config.name}-retention",
            steps=config.retention_steps,
            artifact_dir=config.artifact_dir,
            event_max_events=config.retention_event_max_events,
            history_max_points=config.retention_history_max_points,
        )
    )
    effectiveness = run_adaptive_lr_effectiveness_check(
        EffectivenessConfig(
            name=f"{config.name}-effectiveness",
            steps=config.effectiveness_steps,
            artifact_dir=config.artifact_dir,
            min_relative_improvement=config.min_relative_improvement,
            event_max_events=config.event_max_events,
            history_max_points=config.history_max_points,
        )
    )
    soak_reports = [smoke, retention]
    checks = [
        SoakTestCheck(
            code="all_soaks_passed",
            passed=all(report.passed for report in soak_reports),
            message="All synthetic bridge soak cases passed.",
            context={"passed": sum(1 for report in soak_reports if report.passed), "total": len(soak_reports)},
        ),
        SoakTestCheck(
            code="effectiveness_passed",
            passed=effectiveness.passed,
            message="Adaptive LR effectiveness comparison passed.",
            context={
                "relative_improvement": effectiveness.relative_improvement,
                "mutation_count": effectiveness.mutation_count,
            },
        ),
    ]
    return ValidationSuiteReport(
        name=config.name,
        passed=all(check.passed for check in checks),
        soak_reports=soak_reports,
        effectiveness=effectiveness,
        checks=checks,
    )
