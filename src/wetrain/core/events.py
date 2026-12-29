from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .event_stream import EventStream


@dataclass(slots=True)
class Event:
    kind: str
    message: str
    step: int
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EventLogConfig:
    max_events: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"max_events": self.max_events}


@dataclass
class EventLog:
    events: deque[Event] = field(default_factory=deque)
    config: EventLogConfig = field(default_factory=EventLogConfig)
    dropped_events: int = 0
    total_events: int = 0
    _stream: EventStream | None = field(default=None, init=False, repr=False)

    def bind_stream(self, stream: "EventStream") -> None:
        """Bind an EventStream so that every emitted event is also published."""
        self._stream = stream

    def emit(self, kind: str, message: str, step: int, **payload: Any) -> Event:
        event = Event(kind=kind, message=message, step=step, payload=payload)
        self.events.append(event)
        self.total_events += 1
        self._trim()
        if self._stream is not None:
            self._stream.publish(event)
        return event

    def timeline(self) -> list[str]:
        return [f"[step={event.step}] {event.kind}: {event.message}" for event in self.events]

    def stats(self) -> dict[str, Any]:
        return {
            "retained_events": len(self.events),
            "dropped_events": self.dropped_events,
            "total_events": self.total_events,
            "max_events": self.config.max_events,
        }

    def _trim(self) -> None:
        max_events = self.config.max_events
        if max_events is None:
            return
        max_events = max(0, max_events)
        while len(self.events) > max_events:
            self.events.popleft()
            self.dropped_events += 1
