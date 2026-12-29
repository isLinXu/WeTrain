from __future__ import annotations

import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from math import isfinite
from time import time
from types import MappingProxyType
from typing import Any

from ..agents import AgentDecision
from .policy import canonical_action

_DEFAULT_TIME = time


def _current_time() -> float:
    canonical_time = time
    if canonical_time is not _DEFAULT_TIME:
        return float(canonical_time())
    shim = sys.modules.get("wetrain.supervisor")
    shim_time = getattr(shim, "time", None) if shim is not None else None
    if callable(shim_time) and shim_time is not _DEFAULT_TIME:
        return float(shim_time())
    return float(canonical_time())


@dataclass(frozen=True, slots=True)
class ReviewRequest:
    agent_name: str
    action: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    step: int = 0
    status: str = "pending"
    execution_path: tuple[int, ...] = ()
    timeline_id: str | None = None
    observed_step: int | None = None
    expires_at: float | None = None
    contributing_agents: tuple[str, ...] = ()
    agent_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", deepcopy(self.payload))
        object.__setattr__(self, "execution_path", tuple(self.execution_path))
        object.__setattr__(self, "contributing_agents", tuple(self.contributing_agents))

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        if name == "payload":
            return deepcopy(value)
        return value


class HumanSupervisor:
    """Applies action approval rules and optionally expires unattended reviews."""

    def __init__(
        self,
        auto_approve: set[str] | None = None,
        *,
        review_timeout_seconds: float | None = None,
    ) -> None:
        if review_timeout_seconds is not None and (
            isinstance(review_timeout_seconds, bool)
            or not isinstance(review_timeout_seconds, (int, float))
            or not isfinite(float(review_timeout_seconds))
            or review_timeout_seconds <= 0
        ):
            raise ValueError("review_timeout_seconds must be finite and greater than zero or None")
        configured_actions = (
            auto_approve
            if auto_approve is not None
            else {"adjust_learning_rate", "record_report", "persist_memory"}
        )
        if any(not isinstance(action, str) or not action for action in configured_actions):
            raise ValueError("auto_approve must contain non-empty action names")
        self.auto_approve = {canonical_action(action) for action in configured_actions}
        self.review_timeout_seconds = (
            float(review_timeout_seconds) if review_timeout_seconds is not None else None
        )
        self._pending_reviews: dict[str, ReviewRequest] = {}
        self._expired_reviews: dict[str, ReviewRequest] = {}
        self._counter: int = 0
        self._agent_ref_counter: int = 0
        self._agent_refs_by_identity: dict[int, str] = {}
        self._agents_by_ref: dict[str, Any] = {}

    @property
    def pending_reviews(self) -> Mapping[str, ReviewRequest]:
        """Expose a live, read-only view of reviews awaiting a human decision."""
        return MappingProxyType(self._pending_reviews)

    @property
    def expired_reviews(self) -> Mapping[str, ReviewRequest]:
        """Expose a live, read-only view of recently expired reviews."""
        return MappingProxyType(self._expired_reviews)

    def is_auto_approved(self, action: str) -> bool:
        """Return whether an action is eligible for automatic execution."""
        return canonical_action(action) in self.auto_approve

    def review(self, agent_name: str, decision: AgentDecision, *, step: int = 0) -> tuple[bool, ReviewRequest]:
        decision.validate()
        approved = self.is_auto_approved(decision.action)
        self._counter += 1
        review_id = f"rev-{self._counter:04d}"
        request = ReviewRequest(
            id=review_id,
            agent_name=agent_name,
            action=decision.action,
            reason=decision.reason,
            payload=deepcopy(decision.payload),
            execution_path=tuple(decision.execution_path),
            step=step,
            status="approved" if approved else "pending",
            expires_at=(
                _current_time() + self.review_timeout_seconds
                if not approved and self.review_timeout_seconds is not None
                else None
            ),
        )
        if not approved:
            self._pending_reviews[review_id] = request
        return approved, request

    def review_for_agent(
        self,
        agent_name: str,
        decision: AgentDecision,
        agent: Any,
        *,
        step: int | None = None,
    ) -> tuple[bool, ReviewRequest]:
        """Review a decision and retain the exact runtime Agent instance.

        This wrapper preserves compatibility with subclasses that override the
        historical ``review(agent_name, decision, *, step=...)`` signature.
        """
        if step is None:
            approved, request = self.review(agent_name, decision)
        else:
            approved, request = self.review(agent_name, decision, step=step)
        object.__setattr__(request, "agent_ref", self.agent_reference(agent))
        return approved, request

    def bind_review_agent(self, request: ReviewRequest, agent: Any) -> str:
        """Bind a legacy pending request to its uniquely resolved Agent."""
        if self._pending_reviews.get(request.id) is not request:
            raise ValueError("Agent identity can only be bound to this supervisor's pending review")
        if request.agent_ref is not None:
            raise ValueError("Reviewed Agent identity cannot be rebound")
        reference = self.agent_reference(agent)
        object.__setattr__(request, "agent_ref", reference)
        return reference

    def update_review_context(
        self,
        request: ReviewRequest,
        *,
        timeline_id: str | None,
        observed_step: int | None,
        contributing_agents: tuple[str, ...] | None = None,
    ) -> None:
        """Attach observation provenance without exposing mutable request fields."""
        object.__setattr__(request, "timeline_id", timeline_id)
        object.__setattr__(request, "observed_step", observed_step)
        if contributing_agents is not None:
            object.__setattr__(request, "contributing_agents", tuple(contributing_agents))

    def agent_reference(self, agent: Any) -> str:
        """Return a stable, supervisor-local identifier for an Agent instance."""
        identity = id(agent)
        reference = self._agent_refs_by_identity.get(identity)
        if reference is not None and self._agents_by_ref.get(reference) is agent:
            return reference
        self._agent_ref_counter += 1
        reference = f"agent-{self._agent_ref_counter:04d}"
        self._agent_refs_by_identity[identity] = reference
        # Keep the object alive for the lifetime of this supervisor so Python
        # cannot reuse its id for a different Agent instance.
        self._agents_by_ref[reference] = agent
        return reference

    def known_agent_reference(self, agent: Any) -> str | None:
        """Return an existing Agent reference without registering a new actor."""
        reference = self._agent_refs_by_identity.get(id(agent))
        if reference is not None and self._agents_by_ref.get(reference) is agent:
            return reference
        return None

    def agent_for_review(self, review_id: str) -> Any | None:
        """Resolve an Agent only while its request remains pending."""
        request = self._pending_reviews.get(review_id)
        if request is None or request.agent_ref is None:
            return None
        return self._agents_by_ref.get(request.agent_ref)

    def expire_pending(
        self,
        *,
        now: float | None = None,
        review_id: str | None = None,
    ) -> list[ReviewRequest]:
        """Remove and return requests whose approval deadline has passed."""
        current = _current_time() if now is None else float(now)
        if not isfinite(current):
            raise ValueError("now must be finite")
        candidates = (
            [(review_id, self._pending_reviews.get(review_id))]
            if review_id is not None
            else list(self._pending_reviews.items())
        )
        expired: list[ReviewRequest] = []
        for key, request in candidates:
            if request is None or request.expires_at is None or current < request.expires_at:
                continue
            self._pending_reviews.pop(key, None)
            object.__setattr__(request, "status", "expired")
            expired.append(request)
            self._expired_reviews[key] = request
            if len(self._expired_reviews) > 1024:
                oldest = next(iter(self._expired_reviews))
                self._expired_reviews.pop(oldest)
        return expired

    def is_expired(self, review_id: str) -> bool:
        """Report whether a recent request expired, even after it left the pending queue."""
        return review_id in self._expired_reviews

    def resolve(
        self,
        review_id: str,
        *,
        approved: bool,
        now: float | None = None,
    ) -> ReviewRequest | None:
        expired = self.expire_pending(now=now, review_id=review_id)
        if expired:
            return expired[0]
        if review_id in self._expired_reviews:
            return self._expired_reviews[review_id]
        req = self._pending_reviews.pop(review_id, None)
        if req is None:
            return None
        object.__setattr__(req, "status", "approved" if approved else "rejected")
        return req

    def review_proposal(self, proposal: Any) -> tuple[bool, bool]:
        action = canonical_action(proposal.action)
        approval_required = proposal.risk == "high" or action not in self.auto_approve
        if not approval_required:
            return True, False
        return action in self.auto_approve, True


def review_request_to_dict(request: ReviewRequest) -> dict[str, Any]:
    return asdict(request)


def update_review_request_context(
    request: Any,
    *,
    timeline_id: str | None,
    observed_step: int | None,
    contributing_agents: tuple[str, ...] | None = None,
) -> None:
    """Update trusted provenance fields while keeping review facts read-only."""
    if isinstance(request, ReviewRequest):
        object.__setattr__(request, "timeline_id", timeline_id)
        object.__setattr__(request, "observed_step", observed_step)
        if contributing_agents is not None:
            object.__setattr__(request, "contributing_agents", tuple(contributing_agents))
        return
    request.timeline_id = timeline_id
    request.observed_step = observed_step
    if contributing_agents is not None:
        request.contributing_agents = contributing_agents
