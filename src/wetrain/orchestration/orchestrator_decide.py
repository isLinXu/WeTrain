"""Decide-phase logic for the agent orchestrator.

Handles decision gathering, blackboard publishing, multi-agent coordination,
distributed decision broadcasting, and asynchronous agent outcome processing.
Application of the selected decisions is delegated to the apply-phase mixin.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from ..agents.base import _decide_with_goal, _observe_with_goal
from ..core.state import TrainingState
from ._orchestrator_async import _TERMINAL_STATUSES, _AsyncDistributedDecideMixin
from .agent_shared import (
    AgentSnapshot,
    GovernanceSharedPayload,
    HaltIntentSharedPayload,
    MemoryPriorSharedPayload,
    SharedAgentBus,
    SharedTopic,
    StageMachineSharedPayload,
)
from .composite import _expand_agent_decision
from .coordination import (
    RuntimeAgentIntent,
    RuntimeCoordinationResult,
    overlapping_resource_scope,
)
from .orchestrator_base import AgentRuntimeServices


class DecideMixin(_AsyncDistributedDecideMixin):
    """Decision gathering, coordination, distribution, and async handling."""

    def decide_agent(
        self,
        agent: Any,
        services: AgentRuntimeServices,
        *,
        agent_lock: Any | None = None,
        skip_observe: bool = False,
    ) -> Any | None:
        try:
            if not skip_observe:
                self._inject_memory_suggestions(agent, services)
            if agent_lock is None:
                if not skip_observe:
                    observed_state = deepcopy(services.state)
                    _observe_with_goal(agent, observed_state, deepcopy(services.goal))
                    self._persist_agent_lifecycle(agent, observed_state, services)
                self._deliver_shared_state(agent, services)
                decision_state = deepcopy(services.state)
                decision = _decide_with_goal(
                    agent, services.graph.clone(), decision_state, deepcopy(services.goal),
                )
                self._persist_agent_lifecycle(agent, decision_state, services)
            else:
                with agent_lock:
                    if not skip_observe:
                        observed_state = deepcopy(services.state)
                        _observe_with_goal(agent, observed_state, deepcopy(services.goal))
                        self._persist_agent_lifecycle(agent, observed_state, services)
                    self._deliver_shared_state(agent, services)
                    decision_state = deepcopy(services.state)
                    decision = _decide_with_goal(
                        agent, services.graph.clone(), decision_state, deepcopy(services.goal),
                    )
                    self._persist_agent_lifecycle(agent, decision_state, services)
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "decide", exc, services)
            return None
        return decision

    def observe_agent(
        self,
        agent: Any,
        services: AgentRuntimeServices,
        *,
        agent_lock: Any | None = None,
    ) -> None:
        """Pass-A observe (+ memory inject) without deciding."""
        try:
            self._inject_memory_suggestions(agent, services)
            if agent_lock is None:
                observed_state = deepcopy(services.state)
                _observe_with_goal(agent, observed_state, deepcopy(services.goal))
                self._persist_agent_lifecycle(agent, observed_state, services)
            else:
                with agent_lock:
                    observed_state = deepcopy(services.state)
                    _observe_with_goal(agent, observed_state, deepcopy(services.goal))
                    self._persist_agent_lifecycle(agent, observed_state, services)
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "observe", exc, services)

    def _deliver_shared_state(self, agent: Any, services: AgentRuntimeServices) -> None:
        shared = services.shared
        if shared is None:
            return
        receive = getattr(agent, "receive_shared_state", None)
        if callable(receive):
            receive(shared)

    def _collect_agent_snapshots(self, agent: Any, services: AgentRuntimeServices) -> list[AgentSnapshot]:
        snapshots: list[AgentSnapshot] = []
        publish = getattr(agent, "publish_shared", None)
        if not callable(publish):
            return snapshots
        try:
            produced = publish(deepcopy(services.state))
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "publish_shared", exc, services)
            return snapshots
        if not produced:
            return snapshots
        for item in produced:
            if isinstance(item, AgentSnapshot):
                snapshots.append(item)
        return snapshots

    def _persist_agent_lifecycle(
        self,
        agent: Any,
        snapshot: TrainingState,
        services: AgentRuntimeServices,
    ) -> None:
        """Persist only the agent's own lifecycle telemetry from its snapshot."""
        candidate = snapshot.diagnostics.get("agent_states", {})
        if not isinstance(candidate, dict):
            return
        name = self.agent_name(agent)
        status = candidate.get(name)
        if not isinstance(status, dict):
            return
        current = dict(services.state.diagnostics.get("agent_states", {}))
        current[name] = deepcopy(status)
        services.state.diagnostics["agent_states"] = current

    def _publish_system_shared_snapshots(self, services: AgentRuntimeServices) -> None:
        """Publish orchestrator-owned governance / halt snapshots onto the bus."""
        bus = getattr(self, "shared_bus", None)
        if bus is None:
            return
        step = services.state.step
        tracker = getattr(self, "intervention_tracker", None)
        policy = getattr(self, "intervention_policy", None)
        counts = dict(getattr(tracker, "counts", {}) or {})
        lasts = dict(getattr(tracker, "last_steps", {}) or {})
        budgets: dict[str, dict[str, Any]] = {}
        rules = getattr(policy, "rules", {}) or {}
        for action, rule in rules.items():
            max_calls = getattr(rule, "max_calls", None)
            used = int(counts.get(action, 0))
            remaining = None if max_calls is None else max(0, int(max_calls) - used)
            cooldown = int(getattr(rule, "cooldown_steps", 0) or 0)
            last = lasts.get(action)
            cooldown_remaining = 0
            if last is not None and cooldown > 0:
                cooldown_remaining = max(0, cooldown - (step - int(last)))
            budgets[str(action)] = {
                "max_calls": max_calls,
                "used": used,
                "remaining": remaining,
                "cooldown_steps": cooldown,
                "cooldown_remaining": cooldown_remaining,
                "last_step": last,
            }
        gov = GovernanceSharedPayload(
            action_counts=counts,
            last_steps=lasts,
            action_budgets=budgets,
        )
        bus.publish(
            AgentSnapshot.from_payload(
                agent_name="orchestrator",
                topic=SharedTopic.GOVERNANCE,
                step=step,
                payload=gov.to_dict(),
            )
        )

        status = str(getattr(services.state, "status", "") or "")
        halt_flag = bool(services.state.diagnostics.get("should_stop", False))
        should_stop = halt_flag or status in _TERMINAL_STATUSES
        reason = str(services.state.diagnostics.get("halt_reason", "") or "")
        if should_stop and not reason:
            reason = f"runtime status={status}" if status else "should_stop diagnostic set"
        halt = HaltIntentSharedPayload(
            should_stop=should_stop,
            reason=reason,
            source_agent=str(services.state.diagnostics.get("halt_source_agent"))
            if services.state.diagnostics.get("halt_source_agent") is not None
            else None,
            status=status or None,
        )
        bus.publish(
            AgentSnapshot.from_payload(
                agent_name="orchestrator",
                topic=SharedTopic.HALT_INTENT,
                step=step,
                payload=halt.to_dict(),
            )
        )

        suggestions = services.state.diagnostics.get("memory_suggestions")
        if isinstance(suggestions, list):
            prior = MemoryPriorSharedPayload.from_mapping({"recommendations": suggestions})
            if prior is not None:
                bus.publish(
                    AgentSnapshot.from_payload(
                        agent_name="orchestrator",
                        topic=SharedTopic.MEMORY_PRIOR,
                        step=step,
                        payload=prior.to_dict(),
                    )
                )

    def _publish_shared_pass(self, agents: list[Any], services: AgentRuntimeServices) -> None:
        bus = getattr(self, "shared_bus", None)
        if bus is None:
            bus = SharedAgentBus()
            self.shared_bus = bus
        bus.begin_step(services.state.step)
        for agent in agents:
            for snapshot in self._collect_agent_snapshots(agent, services):
                bus.publish(snapshot)
        # Mirror well-known diagnostics topics when agents only wrote diagnostics.
        stage = services.state.diagnostics.get(SharedTopic.STAGE_MACHINE)
        if isinstance(stage, dict) and bus.get(SharedTopic.STAGE_MACHINE) is None:
            typed = StageMachineSharedPayload.from_phase_status(stage)
            if typed is not None:
                bus.publish(
                    AgentSnapshot.from_payload(
                        agent_name="diagnostics",
                        topic=SharedTopic.STAGE_MACHINE,
                        step=services.state.step,
                        payload=typed.to_dict(),
                    )
                )
        self._publish_system_shared_snapshots(services)
        view = bus.view()
        services.state.diagnostics["agent_shared"] = view
        services.state.diagnostics["agent_shared_meta"] = bus.meta()
        services.shared = bus.as_readonly()

    def _inject_memory_suggestions(self, agent: Any, services: AgentRuntimeServices) -> None:
        retriever = services.memory_retriever
        if retriever is None:
            return
        try:
            suggestions = retriever.recommend_actions(services.state, services.graph)
        except Exception as exc:  # noqa: BLE001
            services.event_log.emit(
                "memory_retrieval_error",
                f"historical suggestion retrieval failed for {self.agent_name(agent)}",
                step=services.state.step,
                exception=repr(exc),
            )
            return
        services.state.diagnostics["memory_suggestions"] = suggestions
        receive = getattr(agent, "receive_memory_suggestions", None)
        if callable(receive):
            receive(suggestions)

    def handle_agent(
        self,
        agent: Any,
        services: AgentRuntimeServices,
        *,
        agent_lock: Any | None = None,
    ) -> None:
        timeline_id, observed_step = services.state.timeline_id, services.state.step
        self.observe_agent(agent, services, agent_lock=agent_lock)
        self._publish_shared_pass([agent], services)
        decision = self.decide_agent(agent, services, agent_lock=agent_lock, skip_observe=True)
        if decision is not None:
            self.apply_agent_decision(
                agent, decision, services, observed_step=observed_step, observed_timeline_id=timeline_id,
            )

    def refresh_blackboard_view(self, state: TrainingState) -> None:
        state.diagnostics["runtime_blackboard"] = self.blackboard.current_view(state.step)

    def publish_agent_intent(self, intent: RuntimeAgentIntent, services: AgentRuntimeServices) -> None:
        self.blackboard.publish(intent)
        self.refresh_blackboard_view(services.state)
        services.event_log.emit(
            "agent_intent",
            f"{intent.agent_name} proposed {intent.action}",
            step=services.state.step,
            resource=intent.resource,
            priority=intent.priority,
            reason=intent.reason,
            payload=dict(intent.payload),
            observed_step=intent.observed_step,
        )

    def handle_agents_coordinated(
        self,
        agents: list[Any],
        services: AgentRuntimeServices,
        *,
        lock_for: Any | None = None,
    ) -> None:
        transport = services.decision_transport
        if transport is not None and transport.is_active():
            self._handle_agents_distributed(agents, services, transport, lock_for=lock_for)
            return

        # Pass A: all agents observe + publish shared snapshots.
        timeline_id, observed_step = services.state.timeline_id, services.state.step
        for agent in agents:
            agent_lock = lock_for(agent) if lock_for is not None else None
            self.observe_agent(agent, services, agent_lock=agent_lock)
        self._publish_shared_pass(agents, services)

        # Pass B: decide with a consistent shared view, then coordinate.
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
        if not intents:
            return

        result = self._coordinate_with_approval(intents, services, lock_for=lock_for)
        for index, intent in enumerate(result.selected):
            prior_status = services.state.status
            self.apply_agent_decision(
                intent.agent, intent.decision, services, observed_step=intent.observed_step,
                observed_timeline_id=timeline_id, contributing_agents=intent.contributors,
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

    def _coordinate_with_approval(
        self,
        intents: list[RuntimeAgentIntent],
        services: AgentRuntimeServices,
        *,
        lock_for: Any | None = None,
    ) -> RuntimeCoordinationResult:
        """Keep proposals awaiting human review out of executable arbitration.

        The initial resolution identifies which manual proposals would have
        won under ordinary priority rules, so those winners still receive a
        review request. The executable resolution then considers only actions
        the supervisor already allows, matching the planner preview contract.
        """
        initial = self.coordinator.coordinate(intents)
        supervisor = self.supervisor
        if supervisor is None:
            self.record_coordination_result(initial, services)
            return initial

        approval_check = getattr(supervisor, "is_auto_approved", None)
        if not callable(approval_check):
            # Preserve the established behavior for custom supervisor objects
            # that do not expose HumanSupervisor's eligibility contract.
            self.record_coordination_result(initial, services)
            return initial

        approval_blocked = [intent for intent in intents if not approval_check(intent.action)]
        if not approval_blocked:
            self.record_coordination_result(initial, services)
            return initial

        # Only candidates that would otherwise be selected create pending
        # requests. Losing manual proposals remain visible as blocked intents
        # and do not create review-queue noise.
        review_request_ids: dict[int, str] = {}
        pending_queue = getattr(supervisor, "pending_reviews", None)
        for intent in initial.selected:
            if approval_check(intent.action):
                continue
            pending_before = set(pending_queue) if isinstance(pending_queue, Mapping) else set()
            if lock_for is None:
                self.apply_agent_decision(
                    intent.agent,
                    intent.decision,
                    services,
                    observed_step=intent.observed_step,
                    observed_timeline_id=intent.timeline_id,
                    contributing_agents=intent.contributors,
                )
            else:
                with lock_for(intent.agent):
                    self.apply_agent_decision(
                        intent.agent,
                        intent.decision,
                        services,
                        observed_step=intent.observed_step,
                        observed_timeline_id=intent.timeline_id,
                        contributing_agents=intent.contributors,
                    )
            if isinstance(pending_queue, Mapping):
                new_matches = [
                    request
                    for request_id, request in pending_queue.items()
                    if request_id not in pending_before
                    and request.action == intent.action
                    and request.reason == intent.reason
                    and request.agent_name == self.agent_name(intent.agent)
                    and tuple(request.execution_path) == tuple(getattr(intent.decision, "execution_path", ()))
                ]
                if new_matches:
                    review_request_ids[id(intent)] = new_matches[-1].id

        for intent in approval_blocked:
            services.event_log.emit(
                "agent_approval_blocked",
                f"{intent.agent_name}:{intent.action} is excluded pending human approval",
                step=services.state.step,
                agent=intent.agent_name,
                action=intent.action,
                resource=intent.resource,
                priority=intent.priority,
                approval_required=True,
                approved=False,
                observed_step=intent.observed_step,
            )

        eligible = [intent for intent in intents if approval_check(intent.action)]
        result = self.coordinator.coordinate(eligible)
        if initial.deferrals:
            for deferral in initial.deferrals:
                deferral.phase = "approval_candidates"
            for deferral in result.deferrals:
                deferral.phase = "approved_candidates"
            result.deferrals = [*initial.deferrals, *result.deferrals]
            deferred_ids = {id(intent) for intent in result.deferred}
            for deferral in initial.deferrals:
                for intent in deferral.deferred:
                    if id(intent) not in deferred_ids:
                        result.deferred.append(intent)
                        deferred_ids.add(id(intent))
        self.record_coordination_result(result, services)
        manual_winners = {
            id(intent): intent
            for intent in initial.selected
            if not approval_check(intent.action) and id(intent) in review_request_ids
        }
        for conflict in initial.conflicts:
            pending = manual_winners.get(id(conflict.selected))
            if pending is None:
                continue
            eligible_blocked = [
                intent for intent in conflict.blocked if approval_check(intent.action)
            ]
            if not eligible_blocked:
                continue
            fallback = [
                intent
                for intent in result.selected
                if overlapping_resource_scope(conflict.resource, intent.resource) is not None
            ]
            if not fallback:
                continue
            services.event_log.emit(
                "agent_approval_fallback",
                f"approved controls replaced a pending {pending.agent_name}:{pending.action} intent",
                step=services.state.step,
                resource=conflict.resource,
                pending_review={
                    "review_id": review_request_ids[id(pending)],
                    "agent": pending.agent_name,
                    "action": pending.action,
                    "priority": pending.priority,
                },
                eligible_candidates=[intent.to_dict() for intent in eligible_blocked],
                selected=[intent.to_dict() for intent in fallback],
            )
        return result

    def _intents_for_decision(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None,
        timeline_id: str | None,
    ) -> list[RuntimeAgentIntent]:
        try:
            commands = _expand_agent_decision(agent, decision)
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "expand", exc, services, action=decision.action)
            return []
        intents: list[RuntimeAgentIntent] = []
        for command in commands:
            try:
                intents.append(self.coordinator.intent_for(
                    agent=agent,
                    decision=command,
                    step=services.state.step,
                    observed_step=observed_step,
                    timeline_id=timeline_id,
                ))
            except (TypeError, ValueError) as exc:
                self.record_error(
                    agent,
                    "coordinate",
                    exc,
                    services,
                    action=command.action,
                    payload=dict(command.payload),
                )
        return intents

    def record_coordination_result(
        self,
        result: Any,
        services: AgentRuntimeServices,
    ) -> None:
        deferral_by_intent = {
            id(intent): deferral
            for deferral in result.deferrals
            for intent in deferral.deferred
        }
        for deferral in result.deferrals:
            services.event_log.emit(
                "agent_defer_policy",
                f"deferred all intents for {deferral.resource}: {deferral.reason}",
                step=services.state.step,
                resource=deferral.resource,
                reason=deferral.reason,
                minimum_priority=deferral.minimum_priority,
                highest_priority=deferral.highest_priority,
                phase=deferral.phase,
                deferred=[intent.to_dict() for intent in deferral.deferred],
            )

        for conflict in result.conflicts:
            self.blackboard.record_conflict(conflict)
            services.event_log.emit(
                "agent_conflict",
                f"selected {conflict.selected.agent_name}:{conflict.selected.action} for {conflict.resource}",
                step=services.state.step,
                resource=conflict.resource,
                selected=conflict.selected.to_dict(),
                blocked=[intent.to_dict() for intent in conflict.blocked],
            )
            for blocked in conflict.blocked:
                services.event_log.emit(
                    "agent_conflict_blocked",
                    f"blocked {blocked.agent_name}:{blocked.action}",
                    step=services.state.step,
                    resource=blocked.resource,
                    selected_agent=conflict.selected.agent_name,
                    selected_action=conflict.selected.action,
                    blocked_action=blocked.action,
                )

        for deferred in result.deferred:
            deferral = deferral_by_intent.get(id(deferred))
            services.event_log.emit(
                "agent_deferred",
                f"deferred {deferred.agent_name}:{deferred.action}",
                step=services.state.step,
                resource=deferred.resource,
                priority=deferred.priority,
                observed_step=deferred.observed_step,
                **(
                    {
                        "defer_reason": deferral.reason,
                        "minimum_priority": deferral.minimum_priority,
                        "deferral_phase": deferral.phase,
                    }
                    if deferral is not None
                    else {}
                ),
            )

        services.state.diagnostics["runtime_coordination"] = {
            "intent_count": len(self.blackboard.intents),
            "conflict_count": len(self.blackboard.conflicts),
            "deferred_count": len(result.deferred),
            "merged_count": len(result.merged),
            "deferral_reasons": [deferral.to_dict() for deferral in result.deferrals],
        }
