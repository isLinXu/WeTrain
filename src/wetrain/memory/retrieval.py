"""Similarity retrieval over locally persisted experiment outcomes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from ..core.state import TrainingState
from .core import _outcomes_with_records
from .outcome import MutationOutcome


class ContextualMemoryRetriever:
    """Retrieve outcome evidence from comparable training contexts.

    The implementation deliberately uses a small weighted feature vector and
    linear scan.  WeTrain experiment memory is typically hundreds or thousands
    of records, where this is simpler and more transparent than an external
    vector database or ANN index.
    """

    feature_names = (
        "progress",
        "learning_rate",
        "metric",
        "metric_trend",
        "metric_mean",
        "graph_node_count",
        "metric_cv",
    )

    def __init__(self, memory: Any, *, metric: str = "loss", weights: Sequence[float] | None = None) -> None:
        self.memory = memory
        self.metric = metric
        self.weights = tuple(weights or (0.75, 1.0, 1.25, 2.0, 1.0, 0.25, 1.25))
        if len(self.weights) != len(self.feature_names):
            raise ValueError("ContextualMemoryRetriever.weights must match feature_names.")

    def encode_context(
        self,
        state: TrainingState,
        graph: Any,
        *,
        max_steps: int | None = None,
    ) -> tuple[float, ...]:
        """Encode current training state into a stable, scale-aware vector."""

        value = float(state.metric(self.metric) or 0.0)
        trend = float(state.query(self.metric, aggregation="trend", window=5) or 0.0)
        mean_raw = state.query(self.metric, aggregation="mean", window=5)
        mean = float(mean_raw if mean_raw is not None else value)
        std = float(state.query(self.metric, aggregation="std", window=5) or 0.0)
        scale = max(abs(mean), abs(value), 1e-8)
        metric_cv = min(10.0, std / scale)

        horizon_raw: Any = max_steps or state.runtime.get("max_steps")
        if not isinstance(horizon_raw, (int, float)) or horizon_raw <= 0:
            nodes = getattr(graph, "nodes", {})
            exp_node = nodes.get("experiment") if isinstance(nodes, dict) else None
            if exp_node is not None:
                goal_cfg = getattr(exp_node, "config", {}).get("goal", {})
                if isinstance(goal_cfg, dict):
                    horizon_raw = goal_cfg.get("max_steps")
        horizon = float(horizon_raw) if isinstance(horizon_raw, (int, float)) and horizon_raw > 0 else 1000.0
        progress = min(1.0, max(0.0, float(state.step) / horizon))

        return (
            progress,
            float(state.learning_rate or 0.0),
            value,
            trend,
            mean,
            float(len(getattr(graph, "nodes", {}))),
            metric_cv,
        )

    def retrieve_similar(
        self,
        context: TrainingState | Sequence[float],
        graph: Any | None = None,
        *,
        top_k: int = 5,
    ) -> list[MutationOutcome]:
        """Return the best matching historical outcomes, highest similarity first."""

        if top_k <= 0:
            return []
        if isinstance(context, TrainingState):
            if graph is None:
                raise ValueError("graph is required when retrieving from a TrainingState.")
            query = self.encode_context(context, graph)
        else:
            query = tuple(float(value) for value in context)
        if len(query) != len(self.feature_names):
            raise ValueError("context vector must match feature_names.")

        candidates: list[MutationOutcome] = []
        for outcome in self._outcomes():
            candidate = self._vector_from_outcome(outcome)
            if candidate is None:
                continue
            candidates.append(replace(outcome, similarity=self._similarity(query, candidate)))
        return sorted(candidates, key=lambda item: item.similarity or 0.0, reverse=True)[:top_k]

    def recommend_actions(self, state: TrainingState, graph: Any, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Summarize compatible historical interventions for agents to consume."""

        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for outcome in self.retrieve_similar(state, graph, top_k=top_k):
            key = (outcome.agent_name, outcome.action)
            score = (outcome.similarity or 0.0) * outcome.reward
            item = grouped.setdefault(
                key,
                {
                    "agent_name": outcome.agent_name,
                    "action": outcome.action,
                    "score": 0.0,
                    "evidence": 0,
                    "outcome_ids": [],
                },
            )
            item["score"] += score
            item["evidence"] += 1
            item["outcome_ids"].append(outcome.outcome_id)
        return sorted(grouped.values(), key=lambda item: item["score"], reverse=True)

    def recommend_research_context(
        self,
        question: Any,
        completed_runs: Sequence[Any],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return metric-compatible historical evidence for proposal generators."""

        if top_k <= 0:
            return []
        target_metric = getattr(question, "primary_metric", None) or self.metric
        filtered = [outcome for outcome in self._outcomes() if outcome.metric == target_metric]
        if not filtered:
            return []

        run_Anchor_lrs: list[float] = []
        for run in completed_runs:
            variant = getattr(run, "variant", None)
            if isinstance(variant, dict):
                for key in ("learning_rate", "lr", "optimizer.lr", "lr0"):
                    val = variant.get(key)
                    if isinstance(val, (int, float)):
                        run_Anchor_lrs.append(float(val))

        def _rank_key(outcome: MutationOutcome) -> float:
            base = outcome.reward
            if run_Anchor_lrs and outcome.context and "learning_rate" in outcome.context:
                ctx_lr = float(outcome.context["learning_rate"])
                min_dist = min(abs(ctx_lr - lr) / max(abs(lr), 1e-8) for lr in run_Anchor_lrs)
                proximity_bonus = 1.0 / (1.0 + min_dist)
                return base * (1.0 + 0.5 * proximity_bonus)
            return base

        evidence: list[dict[str, Any]] = []
        for outcome in sorted(filtered, key=_rank_key, reverse=True)[:top_k]:
            evidence.append(
                {
                    "agent": outcome.agent_name,
                    "action": outcome.action,
                    "category": outcome.category,
                    "effect": outcome.causal_effect,
                    "confidence": outcome.confidence,
                    "reward": outcome.reward,
                    "rolled_back": outcome.rolled_back,
                    "context": dict(outcome.context or {}),
                }
            )
        return evidence

    def _outcomes(self) -> list[MutationOutcome]:
        return [outcome for outcome, _record in _outcomes_with_records(self.memory.records())]

    def _vector_from_outcome(self, outcome: MutationOutcome) -> tuple[float, ...] | None:
        context = outcome.context
        if not isinstance(context, dict):
            return None
        try:
            values: list[float] = []
            for name in self.feature_names:
                if name in context:
                    values.append(float(context[name]))
                elif name == "metric_cv":
                    # Backward compatibility for legacy records that stored evaluated_progress instead of metric_cv
                    values.append(float(context.get("evaluated_progress", 0.0)))
                else:
                    return None
            return tuple(values)
        except (KeyError, TypeError, ValueError):
            return None

    def _similarity(self, left: Sequence[float], right: Sequence[float]) -> float:
        weighted_distance = 0.0
        for query, candidate, weight in zip(left, right, self.weights, strict=True):
            scale = max(1.0, abs(query), abs(candidate))
            weighted_distance += weight * ((query - candidate) / scale) ** 2
        return 1.0 / (1.0 + math.sqrt(weighted_distance))
