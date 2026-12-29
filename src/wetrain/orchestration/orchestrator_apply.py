"""Apply-phase logic for the agent orchestrator.

Handles governance review (human supervisor + intervention policy), decision
execution against the mutation surface, intervention accounting, and rollback
snapshot tracking.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from ..agents import AgentDecision
from ..core.protocols import MutationProvider
from ..governance import canonical_action, intervention_rule_requirement
from ..governance.capabilities import UnsupportedActionError
from ..governance.mutation_handler import MutationHandler
from ..governance.runtime_mutation_provider import AgentMutationView
from ..governance.supervisor import review_request_to_dict, update_review_request_context
from .composite import _expand_agent_decision
from .orchestrator_base import AgentRuntimeServices, OrchestratorContext


class ApplyMixin(OrchestratorContext):
    """Governance-gated application of agent decisions."""

    def apply_agent_decision(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        approved_by_human: bool = False,
        observed_timeline_id: str | None = None,
        contributing_agents: tuple[str, ...] | None = None,
    ) -> bool:
        """Apply a command; for chains, return whether any child was applied."""
        return bool(self.apply_agent_decisions(
            agent, decision, services, observed_step=observed_step, approved_by_human=approved_by_human,
            observed_timeline_id=observed_timeline_id, contributing_agents=contributing_agents,
        ))

    def apply_agent_decisions(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        approved_by_human: bool = False,
        observed_timeline_id: str | None = None,
        contributing_agents: tuple[str, ...] | None = None,
    ) -> list[AgentDecision]:
        """Return only successful leaves, so replicas never replay rejected children."""
        # A direct call is a fresh command, but every child of that command
        # must still belong to the timeline where expansion began.
        if observed_timeline_id is None:
            observed_timeline_id = services.state.timeline_id
        if observed_step is None:
            observed_step = services.state.step
        contributors = contributing_agents or (self.agent_name(agent),)
        try:
            commands = _expand_agent_decision(agent, decision)
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "expand", exc, services, action=decision.action)
            return []
        applied = []
        # A legacy approval of the opaque 'chained' wrapper cannot approve its leaves.
        leaf_approved = approved_by_human and decision.action != "chained"
        for index, command in enumerate(commands):
            if observed_timeline_id is not None and self.is_stale_observation(
                services, agent_name=self.agent_name(agent), observed_step=observed_step,
                timeline_id=observed_timeline_id, action=command.action,
            ):
                break
            prior_status = services.state.status
            if self._apply_single_agent_decision(
                agent, command, services, observed_step=observed_step, approved_by_human=leaf_approved,
                observed_timeline_id=observed_timeline_id, contributing_agents=contributors,
            ):
                applied.append(command)
            if services.state.status != prior_status and services.state.status in {
                "stopped", "stopped_by_operator", "failed", "goal_reached", "max_steps_reached",
            }:
                if index + 1 < len(commands):
                    services.event_log.emit(
                        "agent_chain_cancelled", "terminal transition cancelled remaining child decisions",
                        step=services.state.step, status=services.state.status,
                        cancelled=[{"action": item.action, "execution_path": list(item.execution_path)}
                                   for item in commands[index + 1:]],
                    )
                break
        return applied

    def _apply_single_agent_decision(
        self,
        agent: Any,
        decision: AgentDecision,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        approved_by_human: bool = False,
        observed_timeline_id: str | None = None,
        contributing_agents: tuple[str, ...] = (),
    ) -> bool:
        agent_name = self.agent_name(agent)
        handler = services.mutation_handler
        if handler is None and isinstance(services.mutations, MutationHandler):
            handler = services.mutations
        if handler is not None:
            try:
                handler.require_action_ready(decision.action)
            except RuntimeError as exc:
                services.state.diagnostics["intervention_blocked_reason"] = str(exc)
                services.event_log.emit(
                    "intervention_blocked", str(exc), step=services.state.step, action=decision.action,
                )
                return False
            try:
                capabilities = handler.capabilities()
                if capabilities is not None:
                    capabilities.require(decision.action)
            except UnsupportedActionError as exc:
                services.event_log.emit(
                    "capability_blocked", str(exc), step=services.state.step,
                    action=decision.action, execution_path=list(decision.execution_path),
                )
                services.state.diagnostics["capability_blocked_reason"] = str(exc)
                return False
            try:
                normalized_payload = handler.normalize_native_action_payload(
                    decision.action, decision.payload
                )
                if normalized_payload is not None:
                    decision.payload = normalized_payload
            except (TypeError, ValueError) as exc:
                services.event_log.emit(
                    "intervention_blocked",
                    f"native action payload was rejected for {decision.action}",
                    step=services.state.step,
                    action=decision.action,
                    reason=str(exc),
                )
                services.state.diagnostics["intervention_blocked_reason"] = str(exc)
                return False
        if services.state.diagnostics.get("mutation_recovery_required") and decision.action not in {
            "restore_checkpoint", "persist_memory", "record_report", "stop_training", "early_stop",
        }:
            services.event_log.emit(
                "intervention_blocked", "backend recovery is required before further mutations",
                step=services.state.step, action=decision.action,
            )
            return False
        if services.rollback_guard.safety_blocked:
            safety_guard = services.rollback_guard.safety_guard
            safety_decision = safety_guard.decision if safety_guard is not None else None
            reason = safety_decision.reason if safety_decision is not None else "RSI safety guard is blocked"
            services.event_log.emit(
                "rsi_mutation_blocked",
                f"blocked {agent_name}:{decision.action} by RSI safety guard",
                step=services.state.step,
                reason=reason,
            )
            services.state.diagnostics["rsi_safety_blocked"] = True
            return False
        intervention_requirement = intervention_rule_requirement(
            decision.action, self.intervention_policy
        )
        if intervention_requirement is not None:
            services.state.diagnostics["intervention_blocked_reason"] = intervention_requirement
            services.event_log.emit(
                "intervention_blocked",
                intervention_requirement,
                step=services.state.step,
                action=canonical_action(decision.action),
                payload=dict(decision.payload),
                execution_path=list(decision.execution_path),
            )
            return False
        approved = True
        review = None
        if self.supervisor is not None and not approved_by_human:
            try:
                review_for_agent = getattr(self.supervisor, "review_for_agent", None)
                if callable(review_for_agent):
                    approved, review = review_for_agent(agent_name, decision, agent)
                else:
                    approved, review = self.supervisor.review(agent_name, decision)
                update_review_request_context(
                    review,
                    timeline_id=observed_timeline_id or services.state.timeline_id,
                    observed_step=observed_step if observed_step is not None else services.state.step,
                    contributing_agents=contributing_agents or (agent_name,),
                )
            except Exception as exc:  # noqa: BLE001
                self.record_error(agent, "review", exc, services)
                return False
            services.event_log.emit(
                "review",
                f"supervisor reviewed {agent_name}:{decision.action}",
                step=services.state.step,
                approved=approved,
                request=review_request_to_dict(review),
            )
        if not approved:
            services.event_log.emit(
                "review_blocked",
                f"supervisor blocked {agent_name}:{decision.action}",
                step=services.state.step,
                reason=decision.reason,
                execution_path=list(decision.execution_path),
                contributing_agents=list(contributing_agents or (agent_name,)),
            )
            return False

        if self.intervention_policy is not None:
            intervention_review = self.intervention_policy.review(
                decision, services.state, self.intervention_tracker
            )
            if not intervention_review.allowed:
                services.event_log.emit(
                    "intervention_blocked",
                    f"intervention governor blocked {agent_name}:{decision.action}",
                    step=services.state.step,
                    reason=intervention_review.reason,
                    payload=dict(decision.payload),
                    execution_path=list(decision.execution_path),
                )
                services.state.diagnostics["intervention_counts"] = dict(self.intervention_tracker.counts)
                services.state.diagnostics["intervention_blocked_reason"] = intervention_review.reason
                return False

        if observed_timeline_id is not None and self.is_stale_observation(
            services, agent_name=agent_name, observed_step=observed_step,
            timeline_id=observed_timeline_id, action=decision.action,
        ):
            return False
        return self._execute_decision(
            agent,
            decision,
            services,
            observed_step=observed_step,
            contributing_agents=contributing_agents or (agent_name,),
        )

    def _execute_decision(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        contributing_agents: tuple[str, ...] = (),
    ) -> bool:
        agent_name = self.agent_name(agent)
        execution_timeline = services.state.timeline_id
        handler = services.mutation_handler
        if handler is None and isinstance(services.mutations, MutationHandler):
            handler = services.mutations
        try:
            if canonical_action(decision.action) == "restore_checkpoint":
                # Native recovery is not compensatable by a control snapshot;
                # damaged optimizer groups must not prevent a recovery retry.
                rollback_snapshot = None
                snapshot = None
            else:
                rollback_snapshot = services.rollback_guard.snapshot_before(decision, services.graph, services.state)
                snapshot = handler.control_snapshot() if handler is not None else None
        except Exception as exc:  # noqa: BLE001
            self.record_error(agent, "snapshot", exc, services, action=decision.action)
            return False
        staged = deepcopy(self.intervention_tracker)
        actions: list[str] = []
        previous_review = handler.review_mutation if handler is not None else None
        reversible = {
            "adjust_learning_rate", "adjust_entropy_coefficient", "adjust_kl_coefficient",
            "adjust_max_grad_norm", "adjust_data_weights",
        }

        def authorize(action: str, payload: dict[str, Any]) -> None:
            actual = AgentDecision(canonical_action(action), decision.reason, payload)
            requirement = intervention_rule_requirement(actual.action, self.intervention_policy)
            if requirement is not None:
                services.state.diagnostics["intervention_blocked_reason"] = requirement
                services.event_log.emit(
                    "intervention_blocked", requirement, step=services.state.step,
                    action=actual.action, payload=payload,
                )
                raise ValueError(requirement)
            if previous_review is not None:
                previous_review(action, payload)
            if self.intervention_policy is not None:
                review = self.intervention_policy.review(actual, services.state, staged)
                if not review.allowed:
                    services.event_log.emit(
                        "intervention_blocked", review.reason, step=services.state.step,
                        action=actual.action, payload=payload,
                    )
                    raise ValueError(review.reason)
            if self.supervisor is not None and actual.action != canonical_action(decision.action):
                review_for_agent = getattr(self.supervisor, "review_for_agent", None)
                if callable(review_for_agent):
                    allowed, request = review_for_agent(agent_name, actual, agent)
                else:
                    allowed, request = self.supervisor.review(agent_name, actual)
                update_review_request_context(
                    request,
                    timeline_id=execution_timeline,
                    observed_step=observed_step if observed_step is not None else services.state.step,
                )
                if not allowed:
                    raise ValueError(f"supervisor blocked compound mutation: {actual.action}")
            staged.record(actual.action, services.state.step)
            actions.append(actual.action)

        if handler is not None:
            handler.review_mutation = authorize
        agent_mutation_view: AgentMutationView | None = None
        try:
            # Graph is an observation surface. Mutations must use the governed
            # provider so direct config edits cannot become foreign write-backs.
            agent_mutation_view = AgentMutationView(
                services.mutations,
                state=services.state,
                goal=services.goal,
                event_log=services.event_log,
                action=decision.action,
                agent_name=agent_name,
                decision_payload=decision.payload,
            )
            agent.apply(services.graph.clone(), cast(MutationProvider, agent_mutation_view), decision)
        except Exception as exc:  # noqa: BLE001
            restored = False
            if (handler is not None and snapshot is not None
                    and canonical_action(decision.action) != "restore_checkpoint"
                    and set(actions) <= reversible):
                try:
                    handler.restore_control(snapshot)
                    restored = True
                except Exception as restore_exc:  # noqa: BLE001
                    handler.latch_recovery_required(restore_exc)
                    services.state.diagnostics["mutation_restore_error"] = repr(restore_exc)
            if not restored:
                services.state.status = "failed"
                services.state.diagnostics["mutation_recovery_required"] = True
                if handler is not None:
                    handler.latch_recovery_required(exc)
                for action in actions:
                    self.intervention_tracker.record(action, services.state.step)
            self.record_error(agent, "apply", exc, services, action=decision.action, payload=dict(decision.payload))
            return False
        finally:
            if agent_mutation_view is not None:
                agent_mutation_view.close()
            if handler is not None:
                handler.review_mutation = previous_review

        for action in actions or [canonical_action(decision.action)]:
            self.intervention_tracker.record(action, services.state.step)
        services.state.diagnostics["intervention_counts"] = dict(self.intervention_tracker.counts)
        services.state.diagnostics["intervention_last_steps"] = dict(self.intervention_tracker.last_steps)
        services.state.learning_rate = services.learning_rate()
        agent_reference = getattr(self.supervisor, "known_agent_reference", None)
        actor_ref = agent_reference(agent) if callable(agent_reference) else None
        services.event_log.emit(
            "agent_action",
            f"{agent_name} executed {decision.action}",
            step=services.state.step,
            reason=decision.reason,
            payload=dict(decision.payload),
            observed_step=observed_step,
            execution_path=list(getattr(decision, "execution_path", ())),
            contributing_agents=list(contributing_agents or (agent_name,)),
            agent_name=agent_name,
            agent_ref=actor_ref,
        )
        if rollback_snapshot is not None:
            services.rollback_guard.track(
                agent,
                decision,
                services.graph,
                services.state,
                services.goal,
                services.event_log,
                snapshot=rollback_snapshot,
            )
        return True
