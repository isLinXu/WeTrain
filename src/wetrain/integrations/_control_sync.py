"""Collective phase agreement for foreign control-plane steps.

All ranks must enter the same report boundary. Python failures are exchanged
before advancing to the next phase; process loss still relies on the process
group's timeout and the framework's recovery mechanism.
"""
from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from .collectives import ForeignCollective, adapt_collective

T = TypeVar("T")
PROTOCOL_VERSION = 3


@dataclass
class ControlStepSync:
    collective: ForeignCollective
    sequence: int
    step: int | None

    def __post_init__(self) -> None:
        self.collective = adapt_collective(self.collective)

    def run(
        self,
        phase: str,
        operation: Callable[[], T],
        *,
        require_equal: bool = False,
        equal_value_name: str = "native control values",
    ) -> T:
        """Return only after every rank completed this phase successfully."""
        value: T | None = None
        error: Exception | None = None
        try:
            value = operation()
        except Exception as exc:  # noqa: BLE001
            error = exc
        signature = (PROTOCOL_VERSION, self.sequence, self.step, phase)
        try:
            report: dict[str, Any] = {
                "signature": signature,
                "rank": self.collective.rank,
                "world_size": self.collective.world_size,
                "error": repr(error) if error is not None else None,
            }
            if require_equal and error is None:
                report["value"] = value
            reports = self.collective.all_gather_object(report)
            if not isinstance(reports, (list, tuple)) or len(reports) != self.collective.world_size:
                raise ValueError("all_gather_object returned a result count different from world_size")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Foreign {phase} agreement failed; training must stop") from exc
        failures = []
        reference_value = reports[0].get("value") if require_equal and isinstance(reports[0], dict) else None
        for rank, report in enumerate(reports):
            if (
                not isinstance(report, dict)
                or report.get("signature") != signature
                or report.get("rank") != rank
                or report.get("world_size") != self.collective.world_size
            ):
                failures.append(f"rank {rank}: mismatched control sequence, step, phase or rank ordering")
            elif report.get("error") is not None:
                failures.append(f"rank {rank}: {report['error']}")
            elif require_equal and report.get("value") != reference_value:
                failures.append(f"rank {rank}: {equal_value_name} differ across ranks")
        if failures:
            raise RuntimeError(f"Foreign {phase} failed: {'; '.join(failures)}; training must stop") from error
        return cast(T, value)

    def gather(self, phase: str, operation: Callable[[], T]) -> list[T]:
        """Run a local preflight on every rank and return values in rank order."""
        value: T | None = None
        error: Exception | None = None
        try:
            value = operation()
        except Exception as exc:  # noqa: BLE001
            error = exc
        signature = (PROTOCOL_VERSION, self.sequence, self.step, phase)
        try:
            report: dict[str, Any] = {
                "signature": signature,
                "rank": self.collective.rank,
                "world_size": self.collective.world_size,
                "error": repr(error) if error is not None else None,
            }
            if error is None:
                report["value"] = value
            reports = self.collective.all_gather_object(report)
            if not isinstance(reports, (list, tuple)) or len(reports) != self.collective.world_size:
                raise ValueError("all_gather_object returned a result count different from world_size")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Foreign {phase} agreement failed; training must stop") from exc
        failures = []
        values: list[T] = []
        for rank, report in enumerate(reports):
            if (
                not isinstance(report, dict)
                or report.get("signature") != signature
                or report.get("rank") != rank
                or report.get("world_size") != self.collective.world_size
            ):
                failures.append(f"rank {rank}: mismatched control sequence, step, phase or rank ordering")
            elif report.get("error") is not None:
                failures.append(f"rank {rank}: {report['error']}")
            elif "value" not in report:
                failures.append(f"rank {rank}: missing preflight value")
            else:
                values.append(cast(T, report["value"]))
        if failures:
            raise RuntimeError(f"Foreign {phase} failed: {'; '.join(failures)}; training must stop") from error
        return values

    def encode(self, payload: dict[str, Any]) -> bytes:
        # Serialize before phase agreement so rank 0 cannot fail serialization
        # while peers have already entered broadcast_object_list.
        return pickle.dumps({"version": PROTOCOL_VERSION, "sequence": self.sequence, "payload": payload})

    def broadcast(self, encoded: bytes | None) -> dict[str, Any]:
        try:
            wire = self.collective.broadcast_object(encoded, src=0)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("Foreign control-plane broadcast failed") from exc
        if not isinstance(wire, bytes):
            raise ValueError("missing foreign control payload")
        envelope = pickle.loads(wire)
        if (
            not isinstance(envelope, dict)
            or envelope.get("version") != PROTOCOL_VERSION
            or envelope.get("sequence") != self.sequence
            or not isinstance(envelope.get("payload"), dict)
        ):
            raise ValueError("invalid or stale foreign control payload")
        return cast(dict[str, Any], envelope["payload"])
