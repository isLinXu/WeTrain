from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .checkpoint import CheckpointManager
from .core import ExperimentMemory


@dataclass(slots=True)
class ReplayView:
    steps: list[int]
    checkpoints: list[dict[str, Any]]
    memory_records: list[dict[str, Any]]


@dataclass(slots=True)
class ReplayFrame:
    step: int
    checkpoint: dict[str, Any] | None = None
    memory_records: list[dict[str, Any]] | None = None

    @property
    def state(self) -> dict[str, Any] | None:
        if self.checkpoint is None:
            return None
        state = self.checkpoint.get("state")
        return state if isinstance(state, dict) else None

    @property
    def graph(self) -> dict[str, Any] | None:
        if self.checkpoint is None:
            return None
        graph = self.checkpoint.get("graph")
        return graph if isinstance(graph, dict) else None


@dataclass(slots=True)
class ReplayMetricSummary:
    label: str
    metric: str
    final_step: int | None
    final_value: float | None
    best_step: int | None
    best_value: float | None
    delta_from_baseline: float | None = None


class ReplayEngine:
    """Read back structured checkpoints and memory for timeline/replay use cases."""

    def __init__(
        self,
        checkpoint_manager: CheckpointManager | None = None,
        memory: ExperimentMemory | None = None,
    ) -> None:
        self.checkpoint_manager = checkpoint_manager
        self.memory = memory

    def load_step(self, step: int) -> dict[str, Any] | None:
        if self.checkpoint_manager is None:
            return None
        return self.checkpoint_manager.load_step(step)

    def timeline(self, experiment: str | None = None) -> ReplayView:
        steps = self.checkpoint_manager.list_steps() if self.checkpoint_manager is not None else []
        checkpoints = []
        if self.checkpoint_manager is not None:
            for step in steps:
                payload = self.checkpoint_manager.load_step(step)
                if payload is not None:
                    checkpoints.append(payload)
        memory_records = self.memory.timeline(experiment=experiment) if self.memory is not None else []
        return ReplayView(steps=steps, checkpoints=checkpoints, memory_records=memory_records)

    def best_metric(self, metric: str, direction: str = "min") -> dict[str, Any] | None:
        if self.memory is None:
            return None
        return self.memory.best(metric=metric, direction=direction)

    def frames(self, experiment: str | None = None) -> list[ReplayFrame]:
        """Return step-indexed replay frames joined across checkpoints and memory."""

        checkpoints_by_step: dict[int, dict[str, Any]] = {}
        if self.checkpoint_manager is not None:
            for step in self.checkpoint_manager.list_steps():
                payload = self.checkpoint_manager.load_step(step)
                if payload is not None:
                    checkpoints_by_step[step] = payload

        memory_by_step: dict[int, list[dict[str, Any]]] = {}
        if self.memory is not None:
            for record in self.memory.timeline(experiment=experiment):
                record_step = record.get("step")
                if isinstance(record_step, int):
                    memory_by_step.setdefault(record_step, []).append(record)

        steps = sorted(set(checkpoints_by_step) | set(memory_by_step))
        return [
            ReplayFrame(
                step=step,
                checkpoint=checkpoints_by_step.get(step),
                memory_records=memory_by_step.get(step, []),
            )
            for step in steps
        ]

    def metric_series(self, metric: str, experiment: str | None = None) -> list[tuple[int, float]]:
        """Extract a stable `(step, value)` series from memory records, falling back to checkpoints."""

        series: list[tuple[int, float]] = []
        for frame in self.frames(experiment=experiment):
            value: Any | None = None
            for record in reversed(frame.memory_records or []):
                metrics = record.get("metrics", {})
                if metric in metrics:
                    value = metrics[metric]
                    break
            if value is None and frame.state is not None:
                metrics = frame.state.get("metrics", {})
                value = metrics.get(metric)
            if isinstance(value, (int, float)):
                series.append((frame.step, float(value)))
        return series

    def metric_summary(
        self,
        metric: str,
        *,
        label: str | None = None,
        experiment: str | None = None,
        direction: str = "min",
    ) -> ReplayMetricSummary:
        series = self.metric_series(metric, experiment=experiment)
        final_step: int | None = None
        final_value: float | None = None
        best_step: int | None = None
        best_value: float | None = None
        if series:
            final_step, final_value = series[-1]
            best_step, best_value = sorted(series, key=lambda item: item[1], reverse=direction == "max")[0]
        return ReplayMetricSummary(
            label=label or experiment or "replay",
            metric=metric,
            final_step=final_step,
            final_value=final_value,
            best_step=best_step,
            best_value=best_value,
        )


class ReplayComparison:
    """Compare replayed metrics across experiments, restarts, or distributed ranks."""

    def __init__(self, runs: dict[str, ReplayEngine]) -> None:
        self.runs = runs

    def metric_table(
        self,
        metric: str,
        *,
        direction: str = "min",
        experiments: dict[str, str | None] | None = None,
    ) -> list[ReplayMetricSummary]:
        summaries = [
            engine.metric_summary(
                metric,
                label=label,
                experiment=(experiments or {}).get(label, label),
                direction=direction,
            )
            for label, engine in self.runs.items()
        ]
        baseline = next((item.best_value for item in summaries if item.best_value is not None), None)
        if baseline is None:
            return summaries
        return [
            ReplayMetricSummary(
                label=item.label,
                metric=item.metric,
                final_step=item.final_step,
                final_value=item.final_value,
                best_step=item.best_step,
                best_value=item.best_value,
                delta_from_baseline=(None if item.best_value is None else item.best_value - baseline),
            )
            for item in summaries
        ]

    def best_run(
        self,
        metric: str,
        *,
        direction: str = "min",
        experiments: dict[str, str | None] | None = None,
    ) -> ReplayMetricSummary | None:
        summaries = [item for item in self.metric_table(metric, direction=direction, experiments=experiments) if item.best_value is not None]
        if not summaries:
            return None
        return sorted(summaries, key=lambda item: item.best_value or 0.0, reverse=direction == "max")[0]
