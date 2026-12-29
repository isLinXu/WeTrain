"""Production-readiness checks for experiments and run manifests.

The concrete check logic lives here; issue accumulation and scoring are provided
by :class:`wetrain.readiness_scoring.ReadinessScoringMixin`.
"""

from __future__ import annotations

import os
from typing import Any

from ..governance import INTERVENTION_ACTION_DEPENDENCIES, canonical_action
from .readiness_scoring import (
    HIGH_RISK_ACTIONS,
    LLM_AGENT_NAMES,
    MUTATING_ACTIONS,
    SHARDED_BACKEND_MUTATION_ACTIONS,
    ProductionReadinessIssue,
    ProductionReadinessReport,
    ReadinessScoringMixin,
)


class ProductionReadinessChecker(ReadinessScoringMixin):
    """Validate whether a WeTrain run or configuration is production-oriented."""

    def check_experiment(self, experiment: Any) -> ProductionReadinessReport:
        issues: list[ProductionReadinessIssue] = []
        name = str(getattr(experiment, "name", "experiment"))
        goal = getattr(experiment, "goal_config", None)
        graph = getattr(experiment, "graph", None)
        agents = list(getattr(experiment, "agents", []))
        action_names = {canonical_action(action) for action in self._planned_actions(agents, goal, issues)}

        if goal is None:
            self._error(issues, "goal_missing", "Experiment has no goal configuration.", "Configure `.goal(...)`.")
        else:
            if not getattr(goal, "primary_metric", None):
                self._error(issues, "goal_primary_metric_missing", "Goal has no primary metric.", "Set `primary_metric`.")
            if getattr(goal, "target", None) is None:
                self._warning(
                    issues,
                    "goal_target_missing",
                    "Goal has no target value, so success is not machine-checkable.",
                    "Set a numeric target for production runs.",
                )
            if int(getattr(goal, "max_steps", 0) or 0) <= 0:
                self._error(issues, "goal_max_steps_invalid", "Goal max_steps must be positive.", "Set `max_steps > 0`.")

        if graph is None or "optimizer" not in getattr(graph, "nodes", {}):
            if "adjust_learning_rate" in action_names or "switch_optimizer" in action_names:
                self._error(
                    issues,
                    "optimizer_node_missing",
                    "Optimizer-mutating agents are configured but the graph has no optimizer node.",
                    "Add `.optimizer(...)` before production runs.",
                )

        if not bool(getattr(experiment, "enable_checkpoints", False)):
            self._warning(
                issues,
                "checkpoints_disabled",
                "Checkpoints are disabled.",
                "Enable checkpoints or document an external checkpoint owner.",
            )
        if not bool(getattr(experiment, "enable_memory", False)):
            self._warning(
                issues,
                "memory_disabled",
                "Experiment memory is disabled.",
                "Enable memory for auditability and replay.",
            )

        if getattr(experiment, "event_log_config", None) is not None:
            max_events = getattr(experiment.event_log_config, "max_events", None)
            if max_events is None:
                self._warning(
                    issues,
                    "timeline_unbounded",
                    "Timeline retention is unbounded.",
                    "Configure `.timeline(max_events=...)` for long production runs.",
                )

        if getattr(experiment, "state_history_config", None) is not None:
            history = experiment.state_history_config
            if getattr(history, "enabled", True) and getattr(history, "max_points", None) is None:
                self._warning(
                    issues,
                    "state_history_unbounded",
                    "State history retention is unbounded.",
                    "Configure `.state_history(max_points=...)` for long production runs.",
                )

        intervention_policy = getattr(experiment, "intervention_policy", None)
        rollback_policy = getattr(experiment, "rollback_policy", None)
        supervisor = getattr(experiment, "supervisor_policy", None)
        mutating_actions = action_names & MUTATING_ACTIONS
        high_risk_actions = action_names & HIGH_RISK_ACTIONS
        governed_actions = set(mutating_actions)
        for action in mutating_actions:
            governed_actions.update(INTERVENTION_ACTION_DEPENDENCIES.get(action, ()))

        missing_intervention_rules = {
            action for action in governed_actions
            if intervention_policy is None or action not in getattr(intervention_policy, "rules", {})
        }
        if missing_intervention_rules:
            self._error(
                issues,
                "intervention_policy_missing",
                "Training mutations are missing an explicit intervention policy rule.",
                "Add `.interventions(InterventionPolicy...)` with a rule for every planned training mutation.",
                actions=sorted(missing_intervention_rules),
                policy_configured=intervention_policy is not None,
            )

        rollback_enabled = bool(getattr(rollback_policy, "enabled", False))
        if high_risk_actions and supervisor is None:
            self._error(
                issues,
                "high_risk_agent_guard_missing",
                "High-risk structural mutations lack supervisor review; rollback only restores graph/state and cannot undo backend structural side effects.",
                "Add `.supervisor(...)` before production use.",
                actions=sorted(high_risk_actions),
            )
        elif mutating_actions and not rollback_enabled:
            self._warning(
                issues,
                "rollback_missing",
                "Mutating agents are configured without rollback monitoring.",
                "Add `.rollback(monitor_metric=..., window_steps=..., max_regression=...)`.",
                actions=sorted(mutating_actions),
            )

        async_config = getattr(experiment, "async_agent_config", None)
        if async_config is not None and getattr(async_config, "enabled", False):
            if not getattr(async_config, "drain_on_shutdown", True):
                self._warning(
                    issues,
                    "async_agents_do_not_drain",
                    "Async agents are configured not to drain on shutdown.",
                    "Use `drain_on_shutdown=True` for production auditability.",
                )
            if getattr(async_config, "max_staleness", None) is None:
                self._warning(
                    issues,
                    "async_agent_staleness_unbounded",
                    "Async agent decisions have no staleness bound.",
                    "Configure `.async_agents(max_staleness=...)` so old observations cannot authorize late production mutations.",
                )

        self._check_llm_agents(issues, agents)
        self._check_distributed_graph(issues, graph, action_names)
        return self._report(name, issues)

    def check_manifest(self, manifest: dict[str, Any], *, target: str = "artifact") -> ProductionReadinessReport:
        issues: list[ProductionReadinessIssue] = []
        status = manifest.get("status")
        if status not in {"goal_reached", "max_steps_reached"}:
            self._warning(
                issues,
                "run_status_not_successful",
                f"Run status is {status!r}.",
                "Review failed/error runs before promoting artifacts.",
            )

        artifacts = manifest.get("artifacts", {}) if isinstance(manifest.get("artifacts"), dict) else {}
        latest_checkpoint = artifacts.get("latest_checkpoint")
        if not self._path_exists(latest_checkpoint):
            self._error(
                issues,
                "latest_checkpoint_missing",
                "Latest checkpoint path is missing or does not exist.",
                "Ensure checkpointing is enabled and artifacts are preserved.",
                path=latest_checkpoint,
            )

        memory_path = artifacts.get("memory_path")
        if not self._path_exists(memory_path):
            self._warning(
                issues,
                "memory_path_missing",
                "Memory records path is missing or does not exist.",
                "Enable memory or preserve memory artifacts for auditability.",
                path=memory_path,
            )

        memory_records = artifacts.get("memory_records")
        if isinstance(memory_records, int) and memory_records <= 0:
            self._warning(
                issues,
                "memory_records_empty",
                "Memory artifact contains no records.",
                "Run with `MemoryAgent` or enable memory persistence.",
            )

        if artifacts.get("report") is None:
            self._warning(
                issues,
                "run_report_missing",
                "Run report is missing from the manifest.",
                "Include `ReportAgent` for production summaries.",
            )

        event_log = manifest.get("event_log", {}) if isinstance(manifest.get("event_log"), dict) else {}
        if event_log.get("max_events") is None:
            self._warning(
                issues,
                "manifest_timeline_unbounded",
                "Manifest indicates unbounded event retention.",
                "Configure bounded event retention for long production runs.",
            )

        interventions = manifest.get("interventions", {}) if isinstance(manifest.get("interventions"), dict) else {}
        counts = interventions.get("counts", {}) if isinstance(interventions.get("counts"), dict) else {}
        if counts and not manifest.get("runtime_coordination"):
            self._warning(
                issues,
                "coordination_summary_missing",
                "Interventions occurred but runtime coordination summary is missing.",
                "Preserve manifest fields needed for audit and replay.",
            )

        governance_audit = manifest.get("governance_audit")
        if isinstance(governance_audit, dict):
            executed = int(governance_audit.get("executed_actions", 0) or 0)
            if executed > 0 and governance_audit.get("policy_configured") is not True:
                self._warning(
                    issues,
                    "manifest_governance_policy_missing",
                    "Run executed training mutations without an intervention policy.",
                    "Configure `.interventions(InterventionPolicy...)` to bound future mutations.",
                )
            if int(governance_audit.get("rsi_blocks", 0) or 0) > 0:
                self._warning(
                    issues,
                    "manifest_rsi_safety_blocked",
                    "RSI safety guard latched during the run and blocked mutations.",
                    "Review RSI safety diagnostics before promoting this artifact.",
                )

        target_name = str(manifest.get("experiment") or target)
        return self._report(target_name, issues)

    def _planned_actions(
        self,
        agents: list[Any],
        goal: Any | None,
        issues: list[ProductionReadinessIssue] | None = None,
        _depth: int = 0,
    ) -> set[str]:
        actions: set[str] = set()
        for agent in agents:
            try:
                raw_plan = agent.plan(goal) if goal is not None else agent.plan(None)
            except Exception as exc:  # noqa: BLE001
                if issues is not None:
                    self._error(
                        issues,
                        "agent_plan_failed",
                        f"agent.plan() raised {exc.__class__.__name__}.",
                        "Fix the agent plan() implementation before relying on readiness results.",
                        agent=str(getattr(agent, "name", agent.__class__.__name__)),
                        error=repr(exc),
                    )
                raw_plan = {}
            for action in raw_plan.get("actions", []) if isinstance(raw_plan, dict) else []:
                actions.add(str(action))
            children = getattr(agent, "children", None)
            if children and _depth < 4:
                actions.update(self._planned_actions(list(children), goal, issues, _depth + 1))
        return actions

    def _check_llm_agents(self, issues: list[ProductionReadinessIssue], agents: list[Any]) -> None:
        for agent in agents:
            name = str(getattr(agent, "name", agent.__class__.__name__))
            if name not in LLM_AGENT_NAMES and agent.__class__.__name__ != "LLMAdvisorAgent":
                continue
            trigger_every_steps = int(getattr(agent, "trigger_every_steps", 1) or 1)
            if trigger_every_steps <= 1:
                self._warning(
                    issues,
                    "llm_advisor_frequency_high",
                    "LLMAdvisorAgent is configured to run every step.",
                    "Increase `trigger_every_steps` or use async agents to reduce training latency.",
                    agent=name,
                )
            client = getattr(agent, "client", None)
            config = getattr(client, "config", None)
            if config is None:
                continue
            max_tokens = getattr(config, "max_tokens", None)
            if max_tokens is None:
                self._warning(
                    issues,
                    "llm_max_tokens_unbounded",
                    "LLM advisor client has no max token limit.",
                    "Set `max_tokens` for bounded latency and cost.",
                    agent=name,
                )
            requires_key = False
            if hasattr(config, "requires_api_key"):
                try:
                    requires_key = bool(config.requires_api_key())
                except Exception:  # noqa: BLE001
                    requires_key = False
            api_key_env = getattr(config, "api_key_env", None)
            explicit_key = getattr(config, "explicit_api_key", None)
            if requires_key and not explicit_key and (not api_key_env or not os.environ.get(api_key_env)):
                self._error(
                    issues,
                    "llm_api_key_missing",
                    "Cloud LLM advisor requires an API key that is not present in the environment.",
                    "Set the configured API key environment variable before production runs.",
                    agent=name,
                    api_key_env=api_key_env,
                )

    def _check_distributed_graph(
        self,
        issues: list[ProductionReadinessIssue],
        graph: Any | None,
        action_names: set[str],
    ) -> None:
        if graph is None or "torch_model" not in getattr(graph, "nodes", {}):
            return
        config = graph.get("torch_model").config
        execution_mode = config.get("execution_mode")
        world_size = int(config.get("execution_world_size", 1) or 1)
        if execution_mode in {None, "", "single"} and world_size <= 1:
            return

        metric_sync = bool(config.get("execution_metric_sync", False))
        if not metric_sync:
            self._error(
                issues,
                "distributed_not_production_ready",
                "Distributed execution is configured but rank metric synchronization is disabled.",
                "Enable `ExecutionConfig(sync_metrics=True)` so agents observe identical aggregated metrics, "
                "or use single-process mode.",
                execution_mode=execution_mode,
                world_size=world_size,
            )
            return

        sharded_mutations = action_names & SHARDED_BACKEND_MUTATION_ACTIONS
        if not sharded_mutations:
            return

        # FSDP mode gets a lighter warning since parameter mutations are
        # inherently coordinated through the sharding strategy.
        if execution_mode == "fsdp":
            self._warning(
                issues,
                "distributed_fsdp_partial_support",
                "FSDP execution aggregates metrics and broadcasts rank-0 decisions. "
                "Structural mutations (freeze/inject/switch) operate on the unsharded "
                "module view and are coordinated by FSDP's sharding, but full validation "
                "under all sharding strategies is still pending.",
                "Test with your specific sharding strategy before production deployment.",
                execution_mode=execution_mode,
                world_size=world_size,
                actions=sorted(sharded_mutations),
            )
            return

        # DDP mode: metric sync aligns deterministic agents across replicated ranks,
        # and rank-0 decision broadcast keeps non-deterministic agents aligned too.
        # Sharded backends (FSDP/ZeRO 2-3) still need parameter-mutation broadcast
        # before the high-risk structural agents are production-safe there.
        self._warning(
            issues,
            "distributed_sharded_backend_unverified",
            "Distributed runs aggregate metrics and broadcast rank-0 decisions, but sharded-backend "
            "parameter mutations (freeze/inject/switch under FSDP or ZeRO 2-3) are not yet broadcast.",
            "Replicated DDP runs are supported; validate or add parameter-mutation broadcast before "
            "using sharded backends with structural agents.",
            execution_mode=execution_mode,
            world_size=world_size,
            actions=sorted(sharded_mutations),
        )
