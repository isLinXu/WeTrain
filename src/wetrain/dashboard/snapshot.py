"""Dashboard data models and snapshot types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.runtime import RuntimeResult
from ..memory import MemoryGraph
from ..memory.replay import ReplayEngine
from ..ops.search import SearchResult


@dataclass(slots=True)
class DashboardSnapshot:
    """Serializable view for lightweight dashboards and external exports."""

    experiment: str
    state: dict[str, Any]
    graph: dict[str, Any]
    events: list[dict[str, Any]]
    replay: dict[str, Any] = field(default_factory=dict)
    memory_graph: dict[str, Any] | None = None
    search: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_result(
        cls,
        experiment: str,
        result: RuntimeResult,
        *,
        replay: ReplayEngine | None = None,
        primary_metric: str = "loss",
        memory_graph: MemoryGraph | None = None,
        search: SearchResult | None = None,
    ) -> "DashboardSnapshot":
        replay_payload: dict[str, Any] = {}
        if replay is not None:
            frames = replay.frames(experiment=experiment)
            replay_payload = {
                "frame_count": len(frames),
                "steps": [frame.step for frame in frames],
                "metric_series": {
                    primary_metric: replay.metric_series(primary_metric, experiment=experiment),
                },
                "summary": asdict(
                    replay.metric_summary(
                        primary_metric,
                        label=experiment,
                        experiment=experiment,
                        direction="min",
                    )
                ),
            }
        return cls(
            experiment=experiment,
            state=result.state.to_dict(),
            graph=result.graph.snapshot(),
            events=[
                {
                    "kind": event.kind,
                    "message": event.message,
                    "step": event.step,
                    "payload": dict(event.payload),
                }
                for event in result.events.events
            ],
            replay=replay_payload,
            memory_graph=memory_graph.to_dict() if memory_graph is not None else None,
            search=search.to_dict() if search is not None else None,
        )


@dataclass(slots=True)
class DashboardExport:
    json_path: Path
    html_path: Path


@dataclass(slots=True)
class MultiRunDashboardExport:
    json_path: Path
    html_path: Path


@dataclass(slots=True)
class MemoryGraphDashboardExport:
    json_path: Path
    html_path: Path
