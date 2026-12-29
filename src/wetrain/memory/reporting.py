from __future__ import annotations

from dataclasses import dataclass

from ..core.events import EventLog
from ..core.state import TrainingState


@dataclass(slots=True)
class RunReport:
    status: str
    best_metric: float | None
    final_metric: float | None
    learning_rate: float | None
    step: int
    summary: str


def build_report(state: TrainingState, event_log: EventLog, primary_metric: str) -> RunReport:
    final_metric = state.metric(primary_metric)
    summary = (
        f"Run finished with status={state.status}, step={state.step}, "
        f"best_{primary_metric}={state.best_metric}, final_{primary_metric}={final_metric}, "
        f"events={len(event_log.events)}"
    )
    return RunReport(
        status=state.status,
        best_metric=state.best_metric,
        final_metric=final_metric,
        learning_rate=state.learning_rate,
        step=state.step,
        summary=summary,
    )
