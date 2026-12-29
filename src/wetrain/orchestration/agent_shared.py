"""Inter-agent read-only state sharing (decide-time snapshots).

Orthogonal to :class:`~wetrain.coordination.RuntimeBlackboard` (intent conflict
arbitration):

* **SharedAgentBus** — typed snapshots published after ``observe``, readable
  before ``decide``
* **RuntimeBlackboard** — proposed actions competing for the same resource

Agents never mutate each other through this bus. Mutations still go through
``MutationProvider`` + ``InterventionPolicy``.

Well-known topics live in :class:`SharedTopic` with versioned payload helpers
(e.g. :class:`StageMachineSharedPayload`). Unknown topics remain free-form.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, TypeVar

# Bump when well-known payload shapes change incompatibly.
SHARED_SCHEMA_VERSION = 1

T = TypeVar("T")


class SharedTopic:
    """Well-known SharedAgentBus topic names.

    Custom topics are allowed as free-form strings; only these have schemas.
    """

    STAGE_MACHINE = "stage_machine"
    AGENT_LIFECYCLE = "agent_lifecycle"
    GOVERNANCE = "governance"
    HALT_INTENT = "halt_intent"
    MEMORY_PRIOR = "memory_prior"


_KNOWN_TOPICS = frozenset(
    {
        SharedTopic.STAGE_MACHINE,
        SharedTopic.AGENT_LIFECYCLE,
        SharedTopic.GOVERNANCE,
        SharedTopic.HALT_INTENT,
        SharedTopic.MEMORY_PRIOR,
    }
)


@dataclass(frozen=True, slots=True)
class StageMachineSharedPayload:
    """Versioned payload for :attr:`SharedTopic.STAGE_MACHINE`."""

    phase: str
    stall_steps: int = 0
    best_value: float | None = None
    best_step: int = 0
    warmup_steps: int = 0
    plateau_patience: int = 0
    recover_patience: int = 0
    recover_entry_step: int = 0
    phase_history: tuple[tuple[int, str], ...] = ()
    state: str | None = None
    cooldown_remaining: int | None = None
    action_count: int | None = None
    schema_version: int = SHARED_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["phase_history"] = [list(item) for item in self.phase_history]
        return payload

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> StageMachineSharedPayload | None:
        if not isinstance(data, Mapping):
            return None
        phase = data.get("phase")
        if not isinstance(phase, str) or not phase:
            return None
        history_raw = data.get("phase_history", ())
        history: list[tuple[int, str]] = []
        if isinstance(history_raw, (list, tuple)):
            for item in history_raw:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    try:
                        history.append((int(item[0]), str(item[1])))
                    except (TypeError, ValueError):
                        continue
        try:
            stall = int(data.get("stall_steps", 0) or 0)
            best_step = int(data.get("best_step", 0) or 0)
            warmup_steps = int(data.get("warmup_steps", 0) or 0)
            plateau_patience = int(data.get("plateau_patience", 0) or 0)
            recover_patience = int(data.get("recover_patience", 0) or 0)
            recover_entry_step = int(data.get("recover_entry_step", 0) or 0)
            schema_version = int(data.get("schema_version", SHARED_SCHEMA_VERSION) or SHARED_SCHEMA_VERSION)
        except (TypeError, ValueError):
            return None
        best_value = data.get("best_value")
        if best_value is not None:
            try:
                best_value = float(best_value)
            except (TypeError, ValueError):
                best_value = None
        cooldown = data.get("cooldown_remaining")
        action_count = data.get("action_count")
        return cls(
            phase=phase,
            stall_steps=max(0, stall),
            best_value=best_value,
            best_step=best_step,
            warmup_steps=max(0, warmup_steps),
            plateau_patience=max(0, plateau_patience),
            recover_patience=max(0, recover_patience),
            recover_entry_step=recover_entry_step,
            phase_history=tuple(history),
            state=str(data["state"]) if data.get("state") is not None else None,
            cooldown_remaining=int(cooldown) if isinstance(cooldown, (int, float)) else None,
            action_count=int(action_count) if isinstance(action_count, (int, float)) else None,
            schema_version=schema_version,
        )

    @classmethod
    def from_phase_status(cls, status: Mapping[str, Any]) -> StageMachineSharedPayload | None:
        """Build from :meth:`StageMachineAgent.phase_status` dict."""
        return cls.from_mapping({**dict(status), "schema_version": SHARED_SCHEMA_VERSION})


@dataclass(frozen=True, slots=True)
class AgentLifecycleSharedPayload:
    """Versioned payload for :attr:`SharedTopic.AGENT_LIFECYCLE`."""

    state: str
    cooldown_steps: int = 0
    cooldown_remaining: int = 0
    last_action: str | None = None
    last_action_step: int | None = None
    action_count: int = 0
    schema_version: int = SHARED_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> AgentLifecycleSharedPayload | None:
        if not isinstance(data, Mapping):
            return None
        state = data.get("state")
        if not isinstance(state, str) or not state:
            return None
        try:
            return cls(
                state=state,
                cooldown_steps=max(0, int(data.get("cooldown_steps", 0) or 0)),
                cooldown_remaining=max(0, int(data.get("cooldown_remaining", 0) or 0)),
                last_action=str(data["last_action"]) if data.get("last_action") is not None else None,
                last_action_step=(
                    int(data["last_action_step"]) if data.get("last_action_step") is not None else None
                ),
                action_count=max(0, int(data.get("action_count", 0) or 0)),
                schema_version=int(data.get("schema_version", SHARED_SCHEMA_VERSION) or SHARED_SCHEMA_VERSION),
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class GovernanceSharedPayload:
    """Versioned payload for :attr:`SharedTopic.GOVERNANCE`.

    Lets peer agents see remaining intervention budget before they decide.
    """

    action_counts: Mapping[str, int] = field(default_factory=dict)
    last_steps: Mapping[str, int] = field(default_factory=dict)
    action_budgets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    schema_version: int = SHARED_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_counts": dict(self.action_counts),
            "last_steps": dict(self.last_steps),
            "action_budgets": {key: dict(value) for key, value in self.action_budgets.items()},
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> GovernanceSharedPayload | None:
        if not isinstance(data, Mapping):
            return None
        counts_raw = data.get("action_counts", {})
        last_raw = data.get("last_steps", {})
        budgets_raw = data.get("action_budgets", {})
        if not isinstance(counts_raw, Mapping) or not isinstance(last_raw, Mapping):
            return None
        if not isinstance(budgets_raw, Mapping):
            budgets_raw = {}
        try:
            counts = {str(k): int(v) for k, v in counts_raw.items()}
            lasts = {str(k): int(v) for k, v in last_raw.items()}
            budgets = {
                str(k): dict(v) if isinstance(v, Mapping) else {}
                for k, v in budgets_raw.items()
            }
            schema_version = int(data.get("schema_version", SHARED_SCHEMA_VERSION) or SHARED_SCHEMA_VERSION)
        except (TypeError, ValueError):
            return None
        return cls(
            action_counts=MappingProxyType(counts),
            last_steps=MappingProxyType(lasts),
            action_budgets=MappingProxyType({k: MappingProxyType(v) for k, v in budgets.items()}),
            schema_version=schema_version,
        )


@dataclass(frozen=True, slots=True)
class HaltIntentSharedPayload:
    """Versioned payload for :attr:`SharedTopic.HALT_INTENT`."""

    should_stop: bool
    reason: str = ""
    source_agent: str | None = None
    status: str | None = None
    schema_version: int = SHARED_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> HaltIntentSharedPayload | None:
        if not isinstance(data, Mapping):
            return None
        if "should_stop" not in data:
            return None
        should_stop = data.get("should_stop")
        if not isinstance(should_stop, bool):
            return None
        try:
            return cls(
                should_stop=should_stop,
                reason=str(data.get("reason", "") or ""),
                source_agent=str(data["source_agent"]) if data.get("source_agent") is not None else None,
                status=str(data["status"]) if data.get("status") is not None else None,
                schema_version=int(data.get("schema_version", SHARED_SCHEMA_VERSION) or SHARED_SCHEMA_VERSION),
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class MemoryPriorSharedPayload:
    """Versioned payload for :attr:`SharedTopic.MEMORY_PRIOR`.

    Broadcasts historical causal intervention recommendations retrieved from
    similar past training contexts before agents decide.
    """

    recommendations: tuple[Mapping[str, Any], ...] = ()
    schema_version: int = SHARED_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendations": [dict(item) for item in self.recommendations],
            "schema_version": self.schema_version,
        }

    def score_for(self, *, agent_name: str | None = None, action: str | None = None) -> float | None:
        """Return the aggregated historical score for a matching agent/action."""
        for item in self.recommendations:
            if agent_name is not None and item.get("agent_name") != agent_name:
                continue
            if action is not None and item.get("action") != action:
                continue
            score = item.get("score")
            if isinstance(score, (int, float)):
                return float(score)
        return None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> MemoryPriorSharedPayload | None:
        if not isinstance(data, Mapping):
            return None
        recs_raw = data.get("recommendations")
        if not isinstance(recs_raw, (list, tuple)):
            return None
        recs: list[Mapping[str, Any]] = []
        for item in recs_raw:
            if isinstance(item, Mapping):
                recs.append(MappingProxyType(dict(item)))
        try:
            schema_version = int(data.get("schema_version", SHARED_SCHEMA_VERSION) or SHARED_SCHEMA_VERSION)
        except (TypeError, ValueError):
            return None
        return cls(recommendations=tuple(recs), schema_version=schema_version)


def validate_shared_payload(topic: str, payload: Mapping[str, Any]) -> str | None:
    """Return an error reason if a *known* topic payload is invalid; else ``None``."""
    if topic == SharedTopic.STAGE_MACHINE:
        if StageMachineSharedPayload.from_mapping(payload) is None:
            return "stage_machine payload missing valid 'phase' (or failed parse)"
        return None
    if topic == SharedTopic.AGENT_LIFECYCLE:
        if AgentLifecycleSharedPayload.from_mapping(payload) is None:
            return "agent_lifecycle payload missing valid 'state' (or failed parse)"
        return None
    if topic == SharedTopic.GOVERNANCE:
        if GovernanceSharedPayload.from_mapping(payload) is None:
            return "governance payload missing action_counts/last_steps maps (or failed parse)"
        return None
    if topic == SharedTopic.HALT_INTENT:
        if HaltIntentSharedPayload.from_mapping(payload) is None:
            return "halt_intent payload missing boolean 'should_stop' (or failed parse)"
        return None
    if topic == SharedTopic.MEMORY_PRIOR:
        if MemoryPriorSharedPayload.from_mapping(payload) is None:
            return "memory_prior payload missing 'recommendations' list (or failed parse)"
        return None
    return None


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return deepcopy(value)


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_thaw(item) for item in value]
    return deepcopy(value)


@dataclass(frozen=True, slots=True)
class AgentSnapshot:
    """Immutable snapshot published by one agent for a single topic."""

    agent_name: str
    topic: str
    step: int
    payload: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "topic": self.topic,
            "step": self.step,
            "payload": _thaw(self.payload),
        }

    @classmethod
    def from_payload(
        cls,
        *,
        agent_name: str,
        topic: str,
        step: int,
        payload: Mapping[str, Any],
        validate: bool = True,
    ) -> AgentSnapshot:
        body = dict(payload)
        if "schema_version" not in body and topic in _KNOWN_TOPICS:
            body["schema_version"] = SHARED_SCHEMA_VERSION
        if validate:
            reason = validate_shared_payload(topic, body)
            if reason is not None:
                raise ValueError(f"Invalid shared snapshot for topic={topic!r}: {reason}")
        return cls(
            agent_name=agent_name,
            topic=topic,
            step=int(step),
            payload=_freeze(body),
        )


class AgentSharedState(Protocol):
    """Read-only view of the shared bus for agents about to decide."""

    def get(self, topic: str, *, agent: str | None = None) -> AgentSnapshot | None:
        """Return the latest snapshot for ``topic`` (optionally from ``agent``)."""

    def topic(self, topic: str) -> Mapping[str, AgentSnapshot]:
        """Return ``agent_name → snapshot`` for a topic."""

    def view(self) -> Mapping[str, Any]:
        """Diagnostics-friendly nested mapping."""

    def get_payload(
        self,
        topic: str,
        parser: Callable[[Mapping[str, Any]], T | None],
        *,
        agent: str | None = None,
    ) -> T | None:
        """Parse a typed payload from the latest snapshot for ``topic``."""


@dataclass(frozen=True, slots=True)
class SharedPublishRejection:
    agent_name: str
    topic: str
    reason: str
    step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SharedAgentBus:
    """Step-scoped publisher of read-only agent snapshots.

    Typical orchestrator flow::

        bus.begin_step(step)
        bus.publish(snapshot)
        state.diagnostics["agent_shared"] = bus.view()
        state.diagnostics["agent_shared_meta"] = bus.meta()

    Known topics are soft-validated by default (``strict=False``): invalid
    payloads are rejected and recorded in :attr:`rejections` instead of raising.
    """

    def __init__(self, *, max_snapshots: int = 256, strict: bool = False) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.strict = bool(strict)
        self._step: int | None = None
        self._by_topic: dict[str, dict[str, AgentSnapshot]] = {}
        self._order: list[tuple[str, str]] = []
        self.rejections: list[SharedPublishRejection] = []

    @property
    def step(self) -> int | None:
        return self._step

    def begin_step(self, step: int) -> None:
        """Clear prior-step snapshots and open a new step window."""
        self._step = int(step)
        self._by_topic.clear()
        self._order.clear()
        self.rejections = []

    def clear(self) -> None:
        self._step = None
        self._by_topic.clear()
        self._order.clear()
        self.rejections = []

    def publish(self, snapshot: AgentSnapshot) -> bool:
        """Publish (or replace) a snapshot for ``(topic, agent_name)``.

        Returns ``True`` when accepted. Known-topic validation failures are
        rejected (``False``) unless ``strict=True``, which raises ``ValueError``.
        """
        reason = validate_shared_payload(snapshot.topic, dict(snapshot.payload))
        if reason is not None:
            rejection = SharedPublishRejection(
                agent_name=snapshot.agent_name,
                topic=snapshot.topic,
                reason=reason,
                step=snapshot.step if self._step is None else self._step,
            )
            self.rejections.append(rejection)
            if self.strict:
                raise ValueError(f"SharedAgentBus rejected snapshot: {reason}")
            return False

        if self._step is not None and snapshot.step != self._step:
            snapshot = AgentSnapshot(
                agent_name=snapshot.agent_name,
                topic=snapshot.topic,
                step=self._step,
                payload=snapshot.payload,
            )
        snapshot = AgentSnapshot.from_payload(
            agent_name=snapshot.agent_name, topic=snapshot.topic,
            step=snapshot.step, payload=snapshot.payload,
        )
        topic_map = self._by_topic.setdefault(snapshot.topic, {})
        key = (snapshot.topic, snapshot.agent_name)
        if snapshot.agent_name not in topic_map:
            self._order.append(key)
        topic_map[snapshot.agent_name] = snapshot
        self._trim()
        return True

    def get(self, topic: str, *, agent: str | None = None) -> AgentSnapshot | None:
        topic_map = self._by_topic.get(topic, {})
        if agent is not None:
            return topic_map.get(agent)
        if not topic_map:
            return None
        for topic_key, agent_name in reversed(self._order):
            if topic_key == topic and agent_name in topic_map:
                return topic_map[agent_name]
        return next(iter(topic_map.values()), None)

    def topic(self, topic: str) -> Mapping[str, AgentSnapshot]:
        return MappingProxyType(dict(self._by_topic.get(topic, {})))

    def get_payload(
        self,
        topic: str,
        parser: Callable[[Mapping[str, Any]], T | None],
        *,
        agent: str | None = None,
    ) -> T | None:
        snap = self.get(topic, agent=agent)
        if snap is None:
            return None
        return parser(snap.payload)

    def view(self) -> dict[str, Any]:
        return {
            topic: {name: snap.to_dict() for name, snap in agents.items()}
            for topic, agents in self._by_topic.items()
        }

    def meta(self) -> dict[str, Any]:
        return {
            "schema_version": SHARED_SCHEMA_VERSION,
            "step": self._step,
            "topics": sorted(self._by_topic),
            "snapshot_count": sum(len(values) for values in self._by_topic.values()),
            "rejected_count": len(self.rejections),
            "rejections": [item.to_dict() for item in self.rejections[-16:]],
            "strict": self.strict,
        }

    def as_readonly(self) -> AgentSharedState:
        return _ReadOnlySharedView(self)

    def _trim(self) -> None:
        while len(self._order) > self.max_snapshots:
            topic, agent_name = self._order.pop(0)
            topic_map = self._by_topic.get(topic)
            if topic_map is None:
                continue
            topic_map.pop(agent_name, None)
            if not topic_map:
                self._by_topic.pop(topic, None)


class _ReadOnlySharedView:
    """Thin read-only facade so agents cannot call ``publish``."""

    __slots__ = ("_bus",)

    def __init__(self, bus: SharedAgentBus) -> None:
        self._bus = bus

    def get(self, topic: str, *, agent: str | None = None) -> AgentSnapshot | None:
        return self._bus.get(topic, agent=agent)

    def topic(self, topic: str) -> Mapping[str, AgentSnapshot]:
        return self._bus.topic(topic)

    def view(self) -> Mapping[str, Any]:
        return MappingProxyType(self._bus.view())

    def get_payload(
        self,
        topic: str,
        parser: Callable[[Mapping[str, Any]], T | None],
        *,
        agent: str | None = None,
    ) -> T | None:
        return self._bus.get_payload(topic, parser, agent=agent)


def read_stage_machine(
    shared: AgentSharedState | SharedAgentBus | None = None,
    *,
    state: Any | None = None,
    agent: str | None = None,
) -> StageMachineSharedPayload | None:
    """Resolve a :class:`StageMachineSharedPayload` from bus and/or diagnostics.

    Lookup order:
    1. ``shared.get_payload(STAGE_MACHINE, ...)``
    2. ``state.diagnostics["stage_machine"]``
    3. ``state.diagnostics["agent_shared"]["stage_machine"]`` first publisher
    """
    if shared is not None:
        typed = shared.get_payload(
            SharedTopic.STAGE_MACHINE,
            StageMachineSharedPayload.from_mapping,
            agent=agent,
        )
        if typed is not None:
            return typed
    if state is None:
        return None
    diagnostics = getattr(state, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    direct = StageMachineSharedPayload.from_mapping(diagnostics.get(SharedTopic.STAGE_MACHINE))
    if direct is not None:
        return direct
    shared_diag = diagnostics.get("agent_shared")
    if isinstance(shared_diag, Mapping):
        topic = shared_diag.get(SharedTopic.STAGE_MACHINE)
        if isinstance(topic, Mapping) and topic:
            first = next(iter(topic.values()))
            if isinstance(first, Mapping):
                return StageMachineSharedPayload.from_mapping(first.get("payload"))
    return None


def read_governance(
    shared: AgentSharedState | SharedAgentBus | None = None,
    *,
    state: Any | None = None,
    agent: str | None = None,
) -> GovernanceSharedPayload | None:
    """Resolve governance budget snapshot from bus and/or diagnostics."""
    if shared is not None:
        typed = shared.get_payload(
            SharedTopic.GOVERNANCE,
            GovernanceSharedPayload.from_mapping,
            agent=agent,
        )
        if typed is not None:
            return typed
    if state is None:
        return None
    diagnostics = getattr(state, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    direct = GovernanceSharedPayload.from_mapping(diagnostics.get(SharedTopic.GOVERNANCE))
    if direct is not None:
        return direct
    shared_diag = diagnostics.get("agent_shared")
    if isinstance(shared_diag, Mapping):
        topic = shared_diag.get(SharedTopic.GOVERNANCE)
        if isinstance(topic, Mapping) and topic:
            first = next(iter(topic.values()))
            if isinstance(first, Mapping):
                return GovernanceSharedPayload.from_mapping(first.get("payload"))
    return None


def read_halt_intent(
    shared: AgentSharedState | SharedAgentBus | None = None,
    *,
    state: Any | None = None,
    agent: str | None = None,
) -> HaltIntentSharedPayload | None:
    """Resolve halt intent snapshot from bus and/or diagnostics."""
    if shared is not None:
        typed = shared.get_payload(
            SharedTopic.HALT_INTENT,
            HaltIntentSharedPayload.from_mapping,
            agent=agent,
        )
        if typed is not None:
            return typed
    if state is None:
        return None
    diagnostics = getattr(state, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    direct = HaltIntentSharedPayload.from_mapping(diagnostics.get(SharedTopic.HALT_INTENT))
    if direct is not None:
        return direct
    shared_diag = diagnostics.get("agent_shared")
    if isinstance(shared_diag, Mapping):
        topic = shared_diag.get(SharedTopic.HALT_INTENT)
        if isinstance(topic, Mapping) and topic:
            first = next(iter(topic.values()))
            if isinstance(first, Mapping):
                return HaltIntentSharedPayload.from_mapping(first.get("payload"))
    return None


def read_memory_prior(
    shared: AgentSharedState | SharedAgentBus | None = None,
    *,
    state: Any | None = None,
    agent: str | None = None,
) -> MemoryPriorSharedPayload | None:
    """Resolve historical memory prior snapshot from bus and/or diagnostics."""
    if shared is not None:
        typed = shared.get_payload(
            SharedTopic.MEMORY_PRIOR,
            MemoryPriorSharedPayload.from_mapping,
            agent=agent,
        )
        if typed is not None:
            return typed
    if state is None:
        return None
    diagnostics = getattr(state, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    recs = diagnostics.get("memory_suggestions")
    if isinstance(recs, list):
        direct = MemoryPriorSharedPayload.from_mapping({"recommendations": recs})
        if direct is not None:
            return direct
    shared_diag = diagnostics.get("agent_shared")
    if isinstance(shared_diag, Mapping):
        topic = shared_diag.get(SharedTopic.MEMORY_PRIOR)
        if isinstance(topic, Mapping) and topic:
            first = next(iter(topic.values()))
            if isinstance(first, Mapping):
                return MemoryPriorSharedPayload.from_mapping(first.get("payload"))
    return None


__all__ = [
    "SHARED_SCHEMA_VERSION",
    "AgentLifecycleSharedPayload",
    "AgentSharedState",
    "AgentSnapshot",
    "GovernanceSharedPayload",
    "HaltIntentSharedPayload",
    "MemoryPriorSharedPayload",
    "SharedAgentBus",
    "SharedPublishRejection",
    "SharedTopic",
    "StageMachineSharedPayload",
    "read_governance",
    "read_halt_intent",
    "read_memory_prior",
    "read_stage_machine",
    "validate_shared_payload",
]
