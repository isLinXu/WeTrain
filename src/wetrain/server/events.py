"""WebSocket event stream manager for WeTrain server."""

from __future__ import annotations

from typing import Any

from fastapi import WebSocket


class EventStreamManager:
    """Manage WebSocket connections and broadcast experiment events."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, experiment_name: str) -> None:
        await websocket.accept()
        self._connections.setdefault(experiment_name, []).append(websocket)
        try:
            while True:
                data = await websocket.receive_text()
                # Echo back for health checks; clients can also send commands here.
                await websocket.send_text(f"ack: {data}")
        except Exception:
            pass
        finally:
            self._disconnect(websocket, experiment_name)

    def _disconnect(self, websocket: WebSocket, experiment_name: str) -> None:
        connections = self._connections.get(experiment_name, [])
        if websocket in connections:
            connections.remove(websocket)
        if not connections:
            self._connections.pop(experiment_name, None)

    async def emit(self, experiment_name: str, event_type: str, payload: dict[str, Any]) -> None:
        """Broadcast an event to all WebSocket clients for an experiment."""
        message = {"type": event_type, "payload": payload}
        for websocket in list(self._connections.get(experiment_name, [])):
            try:
                await websocket.send_json(message)
            except Exception:
                pass
