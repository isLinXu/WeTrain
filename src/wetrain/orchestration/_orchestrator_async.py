"""Distributed decision broadcasting and async agent worker handling for DecideMixin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..agents import AgentDecision
from ..torch.distributed_decision import BroadcastDecision, DecisionTransport
from .async_agent import AsyncAgentOutcome, AsyncAgentWorker
from .coordination import RuntimeAgentIntent, RuntimeCoordinationResult
from .orchestrator_base import AgentRuntimeServices, OrchestratorContext

_TERMINAL_STATUSES = frozenset({"goal_reached", "max_steps_reached", "failed", "stopped", "error"})


class _AsyncDistributedDecideMixin(OrchestratorContext):
    """Distributed primary/replica decision sync and async agent worker lifecycle."""

    if TYPE_CHECKING:
        def _publish_shared_pass(self, agents: list[Any], services: AgentRuntimeServices) -> None: ...
        def observe_agent(
            self,
            agent: Any,
            services: AgentRuntimeServices,
            *,
            agent_lock: Any | None = None,
        ) -> None: ...
        def refresh_blackboard_view(self, state: Any) -> None: ...
        def publish_agent_intent(self, intent: RuntimeAgentIntent, services: AgentRuntimeServices) -> None: ...
        def decide_agent(
            self,
            agent: Any,
            services: AgentRuntimeServices,
            *,
            agent_lock: Any | None = None,
            skip_observe: bool = False,
        ) -> Any | None: ...
        def _intents_for_decision(
            self,
            agent: Any,
            decision: Any,
            services: AgentRuntimeServices,
            *,
            observed_step: int | None,
            timeline_id: str | None,
        ) -> list[RuntimeAgentIntent]: ...
        def _coordinate_with_approval(
            self,
            intents: list[RuntimeAgentIntent],
            services: AgentRuntimeServices,
            *,
            lock_for: Any = None,
        ) -> RuntimeCoordinationResult: ...
        def record_coordination_result(
            self,
            coordination: RuntimeCoordinationResult,
            services: AgentRuntimeServices,
        ) -> None: ...

    def _handle_agents_distributed(
        self,
        agents: list[Any],
        services: AgentRuntimeServices,
        transport: DecisionTransport,
        *,
        lock_for: Any | None = None,
    ) -> None:
        """Rank 0 decides and applies; replicas apply the broadcast decisions.

        Only governance-approved decisions cross the wire, so every rank mutates
        identically regardless of agent determinism, and intervention trackers
        stay aligned because replicas record the same actions in the same order.
        """
        agent_index = {id(agent): index for index, agent in enumerate(agents)}
        approved: list[BroadcastDecision] = []
        if transport.is_primary():
            timeline_id, observed_step = services.state.timeline_id, services.state.step
            for agent in agents:
                agent_lock = lock_for(agent) if lock_for is not None else None
                self.observe_agent(agent, services, agent_lock=agent_lock)
            self._publish_shared_pass(agents, services)

            intents: list[RuntimeAgentIntent] = []
            for agent in agents:
                self.refresh_blackboard_view(services.state)
                agent_lock = lock_for(agent) if lock_for is not None else None
                decision = self.decide_agent(agent, services, agent_lock=agent_lock, skip_observe=True)
                if decision is None:
                    continue
                for intent in self._intents_for_decision(
                    agent,
                    decision,
                    services,
                    observed_step=observed_step,
                    timeline_id=timeline_id,
                ):
                    self.publish_agent_intent(intent, services)
                    intents.append(intent)
            if intents:
                result = self._coordinate_with_approval(intents, services, lock_for=lock_for)
                for index, intent in enumerate(result.selected):
                    prior_status = services.state.status
                    for applied in self.apply_agent_decisions(
                        intent.agent, intent.decision, services, observed_step=intent.observed_step,
                        observed_timeline_id=timeline_id, contributing_agents=intent.contributors,
                    ):
                        approved.append(
                            BroadcastDecision(
                                agent_index=agent_index[id(intent.agent)],
                                action=applied.action,
                                reason=applied.reason,
                                payload=dict(applied.payload),
                                observed_step=intent.observed_step,
                                execution_path=applied.execution_path,
                                contributing_agents=intent.contributors,
                            )
                        )
                    if services.state.status != prior_status and services.state.status in (
                        _TERMINAL_STATUSES | {"stopped_by_operator"}
                    ):
                        remaining = result.selected[index + 1 :]
                        if remaining and all(item.agent is intent.agent for item in remaining):
                            services.event_log.emit(
                                "agent_chain_cancelled",
                                "terminal transition cancelled remaining child decisions",
                                step=services.state.step,
                                status=services.state.status,
                                cancelled=[
                                    {
                                        "action": item.action,
                                        "execution_path": list(getattr(item.decision, "execution_path", ())),
                                    }
                                    for item in remaining
                                ],
                            )
                        break
            received = transport.broadcast_decisions(approved)
        else:
            received = transport.broadcast_decisions(None)
            self._apply_broadcast_decisions(agents, received, services)

        services.state.diagnostics["distributed_decision_broadcast"] = {
            "primary": transport.is_primary(),
            "applied": [decision.to_dict() for decision in received],
            "count": len(received),
        }
        transport.barrier()

    def _apply_broadcast_decisions(
        self,
        agents: list[Any],
        decisions: list[BroadcastDecision],
        services: AgentRuntimeServices,
    ) -> None:
        for broadcast in decisions:
            if not 0 <= broadcast.agent_index < len(agents):
                continue
            agent = agents[broadcast.agent_index]
            decision = AgentDecision(
                action=broadcast.action,
                reason=broadcast.reason,
                payload=dict(broadcast.payload),
                execution_path=tuple(broadcast.execution_path),
            )
            services.event_log.emit(
                "agent_decision_replicated",
                f"replica applying {self.agent_name(agent)}:{decision.action} from primary rank",
                step=services.state.step,
                action=decision.action,
                observed_step=broadcast.observed_step,
                contributing_agents=list(
                    broadcast.contributing_agents or (self.agent_name(agent),)
                ),
            )
            self._execute_decision(
                agent,
                decision,
                services,
                observed_step=broadcast.observed_step,
                contributing_agents=broadcast.contributing_agents,
            )

    def handle_async_outcome(
        self,
        outcome: AsyncAgentOutcome,
        worker: AsyncAgentWorker,
        services: AgentRuntimeServices,
    ) -> None:
        self.handle_async_outcomes([outcome], worker, services)

    def handle_async_outcomes(
        self,
        outcomes: list[AsyncAgentOutcome],
        worker: AsyncAgentWorker,
        services: AgentRuntimeServices,
    ) -> None:
        intents: list[RuntimeAgentIntent] = []
        outcome_by_intent: dict[int, AsyncAgentOutcome] = {}
        for outcome in outcomes:
            expanded = self.intents_from_async_outcome(outcome, services)
            if not expanded:
                continue
            for intent in expanded:
                self.publish_agent_intent(intent, services)
                intents.append(intent)
                outcome_by_intent[id(intent)] = outcome

        if not intents:
            return

        result = self._coordinate_with_approval(intents, services, lock_for=worker.lock_for)
        for intent in result.selected:
            prior_status = services.state.status
            with worker.lock_for(intent.agent):
                if self.is_stale_observation(
                    services, agent_name=intent.agent_name, observed_step=intent.observed_step,
                    timeline_id=intent.timeline_id, action=intent.action,
                ):
                    continue
                applied = self.apply_agent_decision(
                    intent.agent,
                    intent.decision,
                    services,
                    observed_step=intent.observed_step,
                    observed_timeline_id=intent.timeline_id,
                    contributing_agents=intent.contributors,
                )
            if not applied:
                continue
            resolved_outcome = outcome_by_intent.get(id(intent))
            services.event_log.emit(
                "agent_async_decision",
                f"{intent.agent_name} decision from step {intent.observed_step} applied at step {services.state.step}",
                step=services.state.step,
                observed_step=intent.observed_step,
                latency_seconds=resolved_outcome.latency_seconds if resolved_outcome is not None else None,
                action=intent.action,
            )
            if services.state.status != prior_status and services.state.status in (
                _TERMINAL_STATUSES | {"stopped_by_operator"}
            ):
                break

    def intents_from_async_outcome(
        self,
        outcome: AsyncAgentOutcome,
        services: AgentRuntimeServices,
    ) -> list[RuntimeAgentIntent]:
        """Expand one completed outcome into resource-specific leaf intents."""
        if self._is_stale_outcome(outcome, services):
            return []
        if outcome.exception is not None:
            self.record_error(outcome.agent, outcome.phase or "decide", RuntimeError(outcome.exception), services)
            return []
        if outcome.decision is None:
            return []
        return self._intents_for_decision(
            outcome.agent,
            outcome.decision,
            services,
            observed_step=outcome.observed_step,
            timeline_id=outcome.timeline_id,
        )

    def intent_from_async_outcome(
        self,
        outcome: AsyncAgentOutcome,
        services: AgentRuntimeServices,
    ) -> RuntimeAgentIntent | None:
        intents = self.intents_from_async_outcome(outcome, services)
        return intents[0] if intents else None

    def _is_stale_outcome(
        self,
        outcome: AsyncAgentOutcome,
        services: AgentRuntimeServices,
    ) -> bool:
        return self.is_stale_observation(
            services, agent_name=outcome.agent_name, observed_step=outcome.observed_step,
            timeline_id=outcome.timeline_id, action=getattr(outcome.decision, "action", None),
        )

    def drain_async_agent_worker(self, worker: AsyncAgentWorker, services: AgentRuntimeServices) -> None:
        self.handle_async_outcomes(worker.drain(), worker, services)
        self._record_async_stats(worker, services)

    def submit_async_agent_state(self, worker: AsyncAgentWorker, services: AgentRuntimeServices, step: int) -> None:
        config = worker.config
        if config.decision_interval <= 0:
            return
        if step % config.decision_interval != 0:
            return
        self._publish_shared_pass([], services)
        submission = worker.submit(services.graph, services.state, goal=services.goal)
        self._record_async_stats(worker, services)
        services.event_log.emit(
            "agent_async_state",
            "submitted state snapshot for async agent decision",
            step=step,
            accepted=submission.accepted,
            dropped_state=submission.dropped_state,
            decision_interval=config.decision_interval,
        )

    def _record_async_stats(self, worker: AsyncAgentWorker, services: AgentRuntimeServices) -> None:
        stats = getattr(worker, "stats", None)
        if not callable(stats):
            return
        services.state.diagnostics["async_agent_stats"] = stats().to_dict()

    def start_async_agent_worker(self, agents: list[Any]) -> AsyncAgentWorker | None:
        if self.async_config is None or not self.async_config.enabled or not agents:
            return None
        worker = AsyncAgentWorker(agents, self.async_config)
        worker.start()
        return worker
