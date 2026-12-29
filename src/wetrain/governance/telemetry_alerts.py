"""Unified Control-Plane Telemetry Router & Alert Webhook Bridge.

Routes structured control-plane events (pre-commit rejections, anchor rollbacks,
collapse early warnings, budget halts, shadow-fork promotions) to:
- Local immutable JSONL audit trails (:class:`JSONLTelemetrySink`)
- Optional external experiment trackers (:class:`SwanLabTelemetrySink`,
  :class:`WandBTelemetrySink`)
- Real-time incident webhooks (:class:`AlertWebhookSink`) supporting **Lark /
  Feishu**, **Slack**, and generic JSON endpoints with severity filtering and
  per-event-type cooldown throttling.

Sink failures are strictly isolated so telemetry/network hiccups can never
crash a training loop.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Any, Protocol

SEVERITY_RANK: dict[str, int] = {
    "info": 10,
    "warning": 20,
    "critical": 30,
}


@dataclass(slots=True)
class ControlPlaneEvent:
    """Structured event emitted by WeTrain control-plane primitives."""

    event_type: str
    step: int
    severity: str = "info"  # "info" | "warning" | "critical"
    message: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.severity not in SEVERITY_RANK:
            raise ValueError(f"severity must be one of {tuple(SEVERITY_RANK)}, got {self.severity!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "step": int(self.step),
            "severity": self.severity,
            "message": self.message,
            "metrics": dict(self.metrics),
            "payload": dict(self.payload),
            "timestamp_utc": self.timestamp_utc,
        }


class TelemetrySink(Protocol):
    """Minimal protocol implemented by all control-plane telemetry sinks."""

    def emit(self, event: ControlPlaneEvent) -> None: ...


class JSONLTelemetrySink:
    """Append-only JSONL sink for control-plane events."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: ControlPlaneEvent) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")


class CallbackTelemetrySink:
    """Adapter sink delegating events to a user-provided Python callable."""

    def __init__(self, fn: Callable[[ControlPlaneEvent], None]) -> None:
        self._fn = fn

    def emit(self, event: ControlPlaneEvent) -> None:
        self._fn(event)


class SwanLabTelemetrySink:
    """Logs control-plane scalar metrics & event counters to an active SwanLab run."""

    def __init__(self, *, swanlab_module: Any = None, prefix: str = "wetrain") -> None:
        self._swanlab = swanlab_module
        self._prefix = prefix.rstrip("/")

    def emit(self, event: ControlPlaneEvent) -> None:
        mod = self._swanlab if self._swanlab is not None else import_module("swanlab")
        log_dict: dict[str, float | int] = {
            f"{self._prefix}/event/{event.event_type}": 1,
            f"{self._prefix}/severity_rank": SEVERITY_RANK[event.severity],
        }
        for key, val in event.metrics.items():
            log_dict[f"{self._prefix}/{key}"] = float(val)
        mod.log(log_dict, step=event.step)


class WandBTelemetrySink:
    """Logs control-plane scalar metrics & event counters to an active W&B run."""

    def __init__(self, *, wandb_module: Any = None, prefix: str = "wetrain") -> None:
        self._wandb = wandb_module
        self._prefix = prefix.rstrip("/")

    def emit(self, event: ControlPlaneEvent) -> None:
        mod = self._wandb if self._wandb is not None else import_module("wandb")
        log_dict: dict[str, float | int] = {
            f"{self._prefix}/event/{event.event_type}": 1,
            f"{self._prefix}/severity_rank": SEVERITY_RANK[event.severity],
        }
        for key, val in event.metrics.items():
            log_dict[f"{self._prefix}/{key}"] = float(val)
        mod.log(log_dict, step=event.step)


def _format_webhook_body(provider: str, event: ControlPlaneEvent) -> dict[str, Any]:
    title = f"[WeTrain:{event.severity.upper()}] {event.event_type} (step={event.step})"
    metrics_text = ", ".join(f"{k}={v:.4g}" for k, v in sorted(event.metrics.items()))
    body_text = f"{title}\n{event.message}" + (f"\nMetrics: {metrics_text}" if metrics_text else "")

    if provider == "lark":
        return {
            "msg_type": "text",
            "content": {"text": body_text},
        }
    if provider == "slack":
        return {"text": body_text}
    return event.to_dict()


def _default_http_post(url: str, body: Mapping[str, Any], timeout: float) -> int:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return int(getattr(resp, "status", 200))


class AlertWebhookSink:
    """Severity-filtered, cooldown-throttled webhook sink (Lark / Slack / Generic)."""

    def __init__(
        self,
        webhook_url: str,
        *,
        provider: str = "lark",
        min_severity: str = "warning",
        cooldown_seconds: float = 30.0,
        timeout_seconds: float = 5.0,
        transport: Callable[[str, Mapping[str, Any], float], int] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if provider not in {"lark", "slack", "generic"}:
            raise ValueError("provider must be 'lark', 'slack', or 'generic'")
        if min_severity not in SEVERITY_RANK:
            raise ValueError(f"min_severity must be one of {tuple(SEVERITY_RANK)}")
        self.webhook_url = webhook_url
        self.provider = provider
        self.min_severity = min_severity
        self.cooldown_seconds = float(cooldown_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self._transport = transport or _default_http_post
        self._clock = clock or monotonic
        self._last_sent_by_type: dict[str, float] = {}
        self.sent_count: int = 0
        self.suppressed_count: int = 0

    def emit(self, event: ControlPlaneEvent) -> None:
        if SEVERITY_RANK[event.severity] < SEVERITY_RANK[self.min_severity]:
            self.suppressed_count += 1
            return

        now = self._clock()
        last = self._last_sent_by_type.get(event.event_type)
        if last is not None and (now - last) < self.cooldown_seconds:
            self.suppressed_count += 1
            return

        body = _format_webhook_body(self.provider, event)
        self._transport(self.webhook_url, body, self.timeout_seconds)
        self._last_sent_by_type[event.event_type] = now
        self.sent_count += 1


class TelemetryRouter:
    """Fan-out router that isolates sink errors so training never crashes."""

    def __init__(self, sinks: list[TelemetrySink] | None = None) -> None:
        self._sinks: list[TelemetrySink] = list(sinks or [])
        self.errors: list[tuple[str, str]] = []

    def add_sink(self, sink: TelemetrySink) -> None:
        self._sinks.append(sink)

    def emit(self, event: ControlPlaneEvent) -> int:
        delivered = 0
        for sink in self._sinks:
            try:
                sink.emit(event)
                delivered += 1
            except Exception as exc:  # pragma: no cover - defensive isolation
                self.errors.append((type(sink).__name__, f"{type(exc).__name__}: {exc}"))
        return delivered


__all__ = [
    "AlertWebhookSink",
    "CallbackTelemetrySink",
    "ControlPlaneEvent",
    "JSONLTelemetrySink",
    "SEVERITY_RANK",
    "SwanLabTelemetrySink",
    "TelemetryRouter",
    "TelemetrySink",
    "WandBTelemetrySink",
]
