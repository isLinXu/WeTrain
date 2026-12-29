from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True)
class BroadcastDecision:
    """A governance-approved decision serialized for cross-rank application.

    Only decisions that already passed supervisor and intervention review on the
    primary rank are broadcast. Replicas apply them verbatim without re-gating,
    so every rank mutates identically and intervention trackers stay in sync.
    """

    agent_index: int
    action: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    observed_step: int | None = None
    execution_path: tuple[int, ...] = ()
    contributing_agents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.contributing_agents, (tuple, list)):
            raise TypeError("contributing_agents must be a sequence of non-empty agent names")
        contributors = tuple(self.contributing_agents)
        if any(not isinstance(name, str) or not name.strip() for name in contributors):
            raise ValueError("contributing_agents must contain non-empty agent names")
        self.contributing_agents = contributors

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_index": self.agent_index,
            "action": self.action,
            "reason": self.reason,
            "payload": dict(self.payload),
            "observed_step": self.observed_step,
            "execution_path": list(self.execution_path),
            "contributing_agents": list(self.contributing_agents),
        }


@runtime_checkable
class DecisionTransport(Protocol):
    """Broadcast primary-rank agent decisions to all ranks.

    Implementations decouple the agent orchestrator from any specific
    distributed backend, mirroring how ``MutationProvider`` isolates agents
    from the runtime.
    """

    def is_active(self) -> bool:
        """Whether more than one rank participates in this run."""

    def is_primary(self) -> bool:
        """Whether this rank owns decision-making (typically rank 0)."""

    def broadcast_decisions(
        self, decisions: list[BroadcastDecision] | None
    ) -> list[BroadcastDecision]:
        """Send (primary) or receive (replica) the approved decision list."""

    def barrier(self) -> None:
        """Synchronize all ranks."""


class LocalDecisionTransport:
    """Single-process transport: never active, so the local path is used."""

    def is_active(self) -> bool:
        return False

    def is_primary(self) -> bool:
        return True

    def broadcast_decisions(
        self, decisions: list[BroadcastDecision] | None
    ) -> list[BroadcastDecision]:
        return list(decisions or [])

    def barrier(self) -> None:
        return None
