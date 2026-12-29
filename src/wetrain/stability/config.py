"""Stability test configuration data classes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SoakTestConfig:
    name: str = "wetrain-soak"
    steps: int = 1000
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))
    event_max_events: int = 500
    history_max_points: int = 500
    learning_rate: float = 0.05
    target_loss: float = 0.0  # Synthetic soak only; workload goals are never replaced.
    enable_checkpoints: bool = True
    enable_memory: bool = True

    def __post_init__(self) -> None:
        self.artifact_dir = Path(self.artifact_dir)
        if self.steps <= 0:
            raise ValueError("SoakTestConfig.steps must be greater than 0.")
        if self.event_max_events <= 0:
            raise ValueError("SoakTestConfig.event_max_events must be greater than 0.")
        if self.history_max_points <= 0:
            raise ValueError("SoakTestConfig.history_max_points must be greater than 0.")


@dataclass(slots=True)
class EffectivenessConfig:
    name: str = "wetrain-effectiveness"
    steps: int = 18
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))
    initial_learning_rate: float = 0.2
    target_learning_rate: float = 0.025
    min_relative_improvement: float = 0.10
    seeds: tuple[int, ...] = (13, 29, 47, 71, 101)
    min_valid_seeds: int = 3
    event_max_events: int = 200
    history_max_points: int = 200

    def __post_init__(self) -> None:
        self.artifact_dir = Path(self.artifact_dir)
        if not isinstance(self.seeds, (tuple, list)):
            raise ValueError("EffectivenessConfig.seeds must be a tuple or list of integers.")
        self.seeds = tuple(self.seeds)
        if type(self.steps) is not int or self.steps <= 0:
            raise ValueError("EffectivenessConfig.steps must be greater than 0.")
        for name, value in (
            ("initial_learning_rate", self.initial_learning_rate),
            ("target_learning_rate", self.target_learning_rate),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0.0
            ):
                raise ValueError(f"EffectivenessConfig.{name} must be finite and greater than 0.")
        if type(self.event_max_events) is not int or self.event_max_events <= 0:
            raise ValueError("EffectivenessConfig.event_max_events must be greater than 0.")
        if type(self.history_max_points) is not int or self.history_max_points <= 0:
            raise ValueError("EffectivenessConfig.history_max_points must be greater than 0.")
        if not self.seeds:
            raise ValueError("EffectivenessConfig.seeds must contain at least one seed.")
        if any(type(seed) is not int for seed in self.seeds):
            raise ValueError("EffectivenessConfig.seeds must contain only integers.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("EffectivenessConfig.seeds must be unique.")
        if type(self.min_valid_seeds) is not int or not 1 <= self.min_valid_seeds <= len(self.seeds):
            raise ValueError("EffectivenessConfig.min_valid_seeds must be between 1 and the number of seeds.")
        if (
            isinstance(self.min_relative_improvement, bool)
            or not isinstance(self.min_relative_improvement, (int, float))
            or not math.isfinite(float(self.min_relative_improvement))
            or self.min_relative_improvement < 0.0
        ):
            raise ValueError("EffectivenessConfig.min_relative_improvement must be finite and non-negative.")


@dataclass(slots=True)
class ValidationSuiteConfig:
    name: str = "wetrain-validation"
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))
    smoke_steps: int = 30
    retention_steps: int = 80
    effectiveness_steps: int = 18
    event_max_events: int = 80
    history_max_points: int = 30
    retention_event_max_events: int = 16
    retention_history_max_points: int = 8
    min_relative_improvement: float = 0.10

    def __post_init__(self) -> None:
        self.artifact_dir = Path(self.artifact_dir)
        values = {
            "smoke_steps": self.smoke_steps,
            "retention_steps": self.retention_steps,
            "effectiveness_steps": self.effectiveness_steps,
            "event_max_events": self.event_max_events,
            "history_max_points": self.history_max_points,
            "retention_event_max_events": self.retention_event_max_events,
            "retention_history_max_points": self.retention_history_max_points,
        }
        for name, value in values.items():
            if value <= 0:
                raise ValueError(f"ValidationSuiteConfig.{name} must be greater than 0.")
