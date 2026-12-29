from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.runtime import RuntimeResult
from ..research import ResearchReport, ResearchRunResult


@dataclass(slots=True)
class TorchAutoTrainConfig:
    """Configuration for small torch-backed AutoTrain sweeps."""

    name: str = "autotrain"
    primary_metric: str = "loss"
    direction: str = "min"
    target: float | None = None
    seed: int = 0
    max_steps: int = 20
    candidate_learning_rates: list[float] = field(default_factory=lambda: [0.1, 0.03, 0.01])
    max_rounds: int = 1
    max_proposals_per_round: int | None = None
    adaptive_lr_factors: tuple[float, ...] = (0.5, 1.5)
    selection_metric: str = "best_metric"
    device: str = "auto"
    prefer_mps: bool = True
    artifact_root: Path | str = Path("artifacts")
    enable_checkpoints: bool = True
    enable_memory: bool = True
    warmup_steps: int = 0
    gradient_max_norm: float | None = None
    early_stopping_patience: int | None = None
    adaptive_lr_patience: int | None = 3
    history_max_points: int | None = 200
    timeline_max_events: int | None = 1000

    def __post_init__(self) -> None:
        if self.direction not in {"min", "max"}:
            raise ValueError("TorchAutoTrainConfig.direction must be 'min' or 'max'.")
        if self.max_steps <= 0:
            raise ValueError("TorchAutoTrainConfig.max_steps must be greater than 0.")
        if type(self.seed) is not int or not 0 <= self.seed <= (2**63 - 1):
            raise ValueError("TorchAutoTrainConfig.seed must be an integer in [0, 2**63 - 1].")
        if self.max_rounds <= 0:
            raise ValueError("TorchAutoTrainConfig.max_rounds must be greater than 0.")
        if not self.candidate_learning_rates:
            raise ValueError("TorchAutoTrainConfig.candidate_learning_rates must not be empty.")
        self.artifact_root = Path(self.artifact_root)


@dataclass(slots=True)
class TorchAutoTrainResult:
    """Result bundle returned by the torch AutoTrain helper."""

    report: ResearchReport
    runtime_results: dict[str, RuntimeResult]
    device: str
    config: TorchAutoTrainConfig

    @property
    def best_run(self) -> ResearchRunResult | None:
        return self.report.best_run

    @property
    def best_runtime_result(self) -> RuntimeResult | None:
        if self.best_run is None:
            return None
        return self.runtime_results.get(self.best_run.proposal_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "config": {
                "name": self.config.name,
                "primary_metric": self.config.primary_metric,
                "direction": self.config.direction,
                "target": self.config.target,
                "seed": self.config.seed,
                "max_steps": self.config.max_steps,
                "candidate_learning_rates": list(self.config.candidate_learning_rates),
                "max_rounds": self.config.max_rounds,
                "selection_metric": self.config.selection_metric,
            },
            "report": self.report.to_dict(),
        }
