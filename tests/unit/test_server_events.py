"""Unit tests for WeTrain server EventStreamManager and WebSocket route."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from wetrain.server import app
from wetrain.server.events import EventStreamManager

pytestmark = pytest.mark.server


class _FakeWebSocket:
    """Minimal async WebSocket stand-in for EventStreamManager tests."""

    def __init__(self, *, fail_send: bool = False, messages: list[str] | None = None) -> None:
        self.accepted = False
        self.sent_text: list[str] = []
        self.sent_json: list[dict[str, Any]] = []
        self._fail_send = fail_send
        self._messages = list(messages or ["ping"])
        self._idx = 0

    async def accept(self) -> None:
        self.accepted = True

    async def receive_text(self) -> str:
        if self._idx >= len(self._messages):
            raise RuntimeError("client disconnected")
        msg = self._messages[self._idx]
        self._idx += 1
        return msg

    async def send_text(self, data: str) -> None:
        if self._fail_send:
            raise RuntimeError("send failed")
        self.sent_text.append(data)

    async def send_json(self, data: dict[str, Any]) -> None:
        if self._fail_send:
            raise RuntimeError("send failed")
        self.sent_json.append(data)


def test_event_stream_connect_echo_and_disconnect() -> None:
    manager = EventStreamManager()
    ws = _FakeWebSocket(messages=["hello"])

    async def _run() -> None:
        await manager.connect(ws, "exp-a")  # type: ignore[arg-type]

    asyncio.run(_run())
    assert ws.accepted is True
    assert ws.sent_text == ["ack: hello"]
    assert "exp-a" not in manager._connections


def test_event_stream_emit_broadcasts_to_active_clients() -> None:
    manager = EventStreamManager()
    live = _FakeWebSocket()
    dead = _FakeWebSocket(fail_send=True)
    manager._connections["exp-b"] = [live, dead]  # type: ignore[list-item]

    async def _run() -> None:
        await manager.emit("exp-b", "step", {"loss": 0.5})

    asyncio.run(_run())
    assert live.sent_json == [{"type": "step", "payload": {"loss": 0.5}}]
    assert dead in manager._connections["exp-b"]


def test_event_stream_emit_noop_without_subscribers() -> None:
    manager = EventStreamManager()

    async def _run() -> None:
        await manager.emit("missing", "step", {"loss": 1.0})

    asyncio.run(_run())


def test_websocket_route_accepts_and_echoes() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/experiments/ws-demo") as websocket:
        websocket.send_text("health")
        assert websocket.receive_text() == "ack: health"


def test_websocket_requires_api_key_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WETRAIN_API_KEY", "secret-token")
    client = TestClient(app)
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/experiments/ws-denied"):
            pass
    with client.websocket_connect("/ws/experiments/ws-ok?api_key=secret-token") as websocket:
        websocket.send_text("ping")
        assert websocket.receive_text() == "ack: ping"
    monkeypatch.delenv("WETRAIN_API_KEY", raising=False)
