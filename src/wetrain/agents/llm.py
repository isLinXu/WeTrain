"""LLM-powered advisor agent for bounded training advice."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from math import isfinite
from typing import Any, ClassVar

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..memory.outcome import MutationOutcome
from ..orchestration.llm import LLMMessage, OpenAICompatibleLLMClient
from .base import AgentDecision, BaseAgent


def _finite_config_float(name: str, value: Any) -> float:
    """Return a finite numeric option as float or fail during construction."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


class LLMAdvisorAgent(BaseAgent):
    """Ask an LLM for bounded training advice and map it to safe runtime actions.

    Features:
    - Token budget management: track cumulative token usage and pause when budget exhausted.
    - Retry with exponential backoff on transient LLM failures.
    - Rate limiting: cooldown after each request batch, including no-op/failure.
      Retries within a batch use exponential backoff, not this cooldown.
    """

    name = "llm-advisor-agent"
    default_allowed_actions: ClassVar[frozenset[str]] = frozenset({"adjust_learning_rate"})

    default_allowed_optimizers: ClassVar[frozenset[str]] = frozenset({"sgd", "adam", "adamw"})

    def __init__(
        self,
        client: Any | None = None,
        *,
        trigger_every_steps: int = 1,
        min_lr: float = 1e-5,
        max_lr: float = 1.0,
        allowed_actions: Iterable[str] | None = None,
        allowed_optimizers: Iterable[str] | None = None,
        min_difficulty_scale: float = 0.1,
        max_difficulty_scale: float = 10.0,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        token_budget: int | None = None,
        min_call_interval: float = 0.0,
    ) -> None:
        if type(trigger_every_steps) is not int or trigger_every_steps <= 0:
            raise ValueError("trigger_every_steps must be a positive integer")
        min_lr = _finite_config_float("min_lr", min_lr)
        max_lr = _finite_config_float("max_lr", max_lr)
        if min_lr <= 0 or max_lr < min_lr:
            raise ValueError("LR bounds must satisfy 0 < min_lr <= max_lr")
        min_difficulty_scale = _finite_config_float("min_difficulty_scale", min_difficulty_scale)
        max_difficulty_scale = _finite_config_float("max_difficulty_scale", max_difficulty_scale)
        if min_difficulty_scale <= 0 or max_difficulty_scale < min_difficulty_scale:
            raise ValueError("difficulty bounds must satisfy 0 < min_difficulty_scale <= max_difficulty_scale")
        if type(max_retries) is not int:
            raise ValueError("max_retries must be an integer")
        if token_budget is not None and (type(token_budget) is not int or token_budget < 0):
            raise ValueError("token_budget must be a non-negative integer or None")

        retry_base_delay = _finite_config_float("retry_base_delay", retry_base_delay)
        min_call_interval = _finite_config_float("min_call_interval", min_call_interval)

        self.client = client if client is not None else OpenAICompatibleLLMClient()
        self.trigger_every_steps = trigger_every_steps
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.allowed_actions = (
            set(self.default_allowed_actions)
            if allowed_actions is None
            else {str(action) for action in allowed_actions}
        )
        self.allowed_optimizers = (
            set(self.default_allowed_optimizers)
            if allowed_optimizers is None
            else {str(name).strip().lower() for name in allowed_optimizers}
        )
        self.min_difficulty_scale = float(min_difficulty_scale)
        self.max_difficulty_scale = float(max_difficulty_scale)
        # Per-action validators. An action is only reachable when it is both
        # registered here and present in ``allowed_actions`` (white-list gate).
        self._validators: dict[str, Callable[[dict[str, Any]], dict[str, Any] | None]] = {
            "adjust_learning_rate": self._validate_adjust_learning_rate,
            "switch_optimizer": self._validate_switch_optimizer,
            "set_data_curriculum": self._validate_set_data_curriculum,
        }
        self._last_decision_step: int | None = None
        # Retry configuration
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)
        # Token budget tracking
        self.token_budget = token_budget
        self._tokens_used = 0
        # Rate limiting
        self.min_call_interval = max(0.0, min_call_interval)
        self._last_call_time: float | None = None
        # Last exception captured when all retries are exhausted (diagnostics only).
        self._last_error: Exception | None = None
        self._recent_outcomes: list[MutationOutcome] = []
        self._predicted_confidence: float | None = None
        self._confidence_error_sum = 0.0
        self._confidence_observations = 0
        self._memory_suggestions: list[dict[str, Any]] = []
        client_type = type(self.client)
        client_signature: dict[str, Any] = {
            "class": f"{client_type.__module__}.{client_type.__qualname__}",
        }
        client_config_hook = getattr(self.client, "checkpoint_config", None)
        if callable(client_config_hook):
            client_signature["configuration"] = client_config_hook()
        else:
            client_config = getattr(self.client, "config", None)
            model = getattr(client_config, "model", None)
            if isinstance(model, str):
                client_signature["model"] = model
        self._set_checkpoint_config({
            "client": client_signature,
            "trigger_every_steps": self.trigger_every_steps,
            "min_lr": self.min_lr,
            "max_lr": self.max_lr,
            "allowed_actions": sorted(self.allowed_actions),
            "allowed_optimizers": sorted(self.allowed_optimizers),
            "min_difficulty_scale": self.min_difficulty_scale,
            "max_difficulty_scale": self.max_difficulty_scale,
            "max_retries": self.max_retries,
            "retry_base_delay": self.retry_base_delay,
            "token_budget": self.token_budget,
            "min_call_interval": self.min_call_interval,
        })

    @property
    def tokens_used(self) -> int:
        """Return the cumulative number of tokens used by this agent."""
        return self._tokens_used

    @property
    def tokens_remaining(self) -> int | None:
        """Return the remaining token budget, or None if no budget is set."""
        if self.token_budget is None:
            return None
        return max(0, self.token_budget - self._tokens_used)

    @property
    def budget_exhausted(self) -> bool:
        """Return True if the token budget has been exhausted."""
        if self.token_budget is None:
            return False
        return self._tokens_used >= self.token_budget

    def checkpoint_state(self) -> dict[str, Any]:
        cooldown = None
        if self._last_call_time is not None:
            cooldown = max(0.0, self.min_call_interval - (time.monotonic() - self._last_call_time))
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "configuration": {
                "trigger_every_steps": self.trigger_every_steps,
                "min_lr": self.min_lr,
                "max_lr": self.max_lr,
                "allowed_actions": sorted(self.allowed_actions),
                "allowed_optimizers": sorted(self.allowed_optimizers),
                "min_difficulty_scale": self.min_difficulty_scale,
                "max_difficulty_scale": self.max_difficulty_scale,
                "max_retries": self.max_retries,
                "retry_base_delay": self.retry_base_delay,
                "token_budget": self.token_budget,
                "min_call_interval": self.min_call_interval,
            },
            "runtime": {
                "last_decision_step": self._last_decision_step,
                "tokens_used": self._tokens_used,
                "cooldown_remaining": cooldown,
                "recent_outcomes": [outcome.to_dict() for outcome in self._recent_outcomes],
                "predicted_confidence": self._predicted_confidence,
                "confidence_error_sum": self._confidence_error_sum,
                "confidence_observations": self._confidence_observations,
                "memory_suggestions": list(self._memory_suggestions),
            },
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "configuration", "runtime"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("LLMAdvisorAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        config = state["configuration"]
        config_keys = {
            "trigger_every_steps", "min_lr", "max_lr", "allowed_actions", "allowed_optimizers",
            "min_difficulty_scale", "max_difficulty_scale", "max_retries", "retry_base_delay",
            "token_budget", "min_call_interval",
        }
        if not isinstance(config, dict) or set(config) != config_keys:
            raise ValueError("LLMAdvisorAgent checkpoint configuration is invalid")
        if type(config["trigger_every_steps"]) is not int or config["trigger_every_steps"] <= 0:
            raise ValueError("LLMAdvisorAgent checkpoint trigger_every_steps is invalid")
        if type(config["max_retries"]) is not int or config["max_retries"] < 0:
            raise ValueError("LLMAdvisorAgent checkpoint max_retries is invalid")
        for key in (
            "min_lr", "max_lr", "min_difficulty_scale", "max_difficulty_scale", "retry_base_delay",
            "min_call_interval",
        ):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"LLMAdvisorAgent checkpoint {key} must be finite")
        if config["min_lr"] <= 0 or config["max_lr"] < config["min_lr"]:
            raise ValueError("LLMAdvisorAgent checkpoint LR bounds are invalid")
        if config["min_difficulty_scale"] <= 0 or config["max_difficulty_scale"] < config["min_difficulty_scale"]:
            raise ValueError("LLMAdvisorAgent checkpoint difficulty bounds are invalid")
        if config["retry_base_delay"] < 0 or config["min_call_interval"] < 0:
            raise ValueError("LLMAdvisorAgent checkpoint timing settings are invalid")
        if config["token_budget"] is not None and (
            type(config["token_budget"]) is not int or config["token_budget"] < 0
        ):
            raise ValueError("LLMAdvisorAgent checkpoint token_budget is invalid")
        for key in ("allowed_actions", "allowed_optimizers"):
            if not isinstance(config[key], list) or any(not isinstance(item, str) or not item for item in config[key]):
                raise ValueError(f"LLMAdvisorAgent checkpoint {key} is invalid")

        runtime = state["runtime"]
        runtime_keys = {
            "last_decision_step", "tokens_used", "cooldown_remaining", "recent_outcomes", "predicted_confidence",
            "confidence_error_sum", "confidence_observations", "memory_suggestions",
        }
        if not isinstance(runtime, dict) or set(runtime) != runtime_keys:
            raise ValueError("LLMAdvisorAgent checkpoint runtime state is invalid")
        last_step = runtime["last_decision_step"]
        if last_step is not None and (type(last_step) is not int or last_step < 0):
            raise ValueError("LLMAdvisorAgent checkpoint last_decision_step is invalid")
        for key in ("tokens_used", "confidence_observations"):
            if type(runtime[key]) is not int or runtime[key] < 0:
                raise ValueError(f"LLMAdvisorAgent checkpoint {key} is invalid")
        for key in ("cooldown_remaining", "predicted_confidence", "confidence_error_sum"):
            value = runtime[key]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
            ):
                raise ValueError(f"LLMAdvisorAgent checkpoint {key} must be finite or null")
        remaining = runtime["cooldown_remaining"]
        if remaining is not None and not 0 <= remaining <= config["min_call_interval"] + 1e-9:
            raise ValueError("LLMAdvisorAgent checkpoint cooldown is out of range")
        confidence = runtime["predicted_confidence"]
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("LLMAdvisorAgent checkpoint confidence is out of range")
        if runtime["confidence_error_sum"] is None or runtime["confidence_error_sum"] < 0:
            raise ValueError("LLMAdvisorAgent checkpoint confidence_error_sum is invalid")
        outcomes = runtime["recent_outcomes"]
        if not isinstance(outcomes, list) or len(outcomes) > 20:
            raise ValueError("LLMAdvisorAgent checkpoint recent_outcomes is invalid")
        for payload in outcomes:
            if not isinstance(payload, dict):
                raise ValueError("LLMAdvisorAgent checkpoint outcome must be an object")
            try:
                outcome = MutationOutcome.from_dict(payload)
            except (TypeError, ValueError) as exc:
                raise ValueError("LLMAdvisorAgent checkpoint outcome is invalid") from exc
            if not isinstance(outcome.action, str) or not isinstance(outcome.agent_name, str):
                raise ValueError("LLMAdvisorAgent checkpoint outcome identity is invalid")
            if any(not isfinite(float(getattr(outcome, key))) for key in (
                "metric_before", "metric_after", "trend_before", "trend_after", "causal_effect", "confidence"
            )):
                raise ValueError("LLMAdvisorAgent checkpoint outcome contains a non-finite value")
        if not isinstance(runtime["memory_suggestions"], list) or any(
            not isinstance(item, dict) for item in runtime["memory_suggestions"]
        ):
            raise ValueError("LLMAdvisorAgent checkpoint memory_suggestions is invalid")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        config = state["configuration"]
        for key in (
            "trigger_every_steps", "min_lr", "max_lr", "min_difficulty_scale", "max_difficulty_scale",
            "max_retries", "retry_base_delay", "token_budget", "min_call_interval",
        ):
            setattr(self, key, config[key])
        self.allowed_actions = set(config["allowed_actions"])
        self.allowed_optimizers = set(config["allowed_optimizers"])
        runtime = state["runtime"]
        self._last_decision_step = runtime["last_decision_step"]
        self._tokens_used = runtime["tokens_used"]
        remaining = runtime["cooldown_remaining"]
        self._last_call_time = (
            None if remaining is None else time.monotonic() - max(0.0, self.min_call_interval - remaining)
        )
        self._recent_outcomes = [MutationOutcome.from_dict(item) for item in runtime["recent_outcomes"]]
        self._predicted_confidence = runtime["predicted_confidence"]
        self._confidence_error_sum = float(runtime["confidence_error_sum"])
        self._confidence_observations = runtime["confidence_observations"]
        self._memory_suggestions = [dict(item) for item in runtime["memory_suggestions"]]
        self._last_error = None

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.step <= 0 or state.step == self._last_decision_step:
            return None
        if state.step % self.trigger_every_steps != 0:
            return None
        if self.budget_exhausted:
            return None
        # Rate limiting
        now = time.monotonic()
        if self._last_call_time is not None and now - self._last_call_time < self.min_call_interval:
            return None

        try:
            advice = self._call_with_retry(graph, state)
        finally:
            # A no-op or failed request still consumed service resources. Start
            # the next batch's cooldown after this batch (including retries).
            self._last_call_time = time.monotonic()
        if advice is None:
            return None
        validated = self._validate_advice(advice)
        if validated is None:
            return None
        self._last_decision_step = state.step
        return AgentDecision(
            action=validated["action"],
            reason=validated["reason"],
            payload=dict(validated["payload"]),
        )

    def _call_with_retry(self, graph: Graph, state: TrainingState) -> dict[str, Any] | None:
        """Call the LLM with retry logic and token budget tracking."""
        messages = self._messages(graph, state)
        self._last_error = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self.client.complete_json(messages, temperature=0.0)
                self._predicted_confidence = self._confidence_from_advice(result)
                # Estimate token usage (rough: ~4 chars per token for English, ~2 for JSON)
                estimated_tokens = max(1, len(json.dumps(result)) // 3)
                self._tokens_used += estimated_tokens
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    time.sleep(delay)
        # All retries exhausted — record last error for diagnostics, then skip step.
        self._last_error = last_exc
        return None

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        if decision.action == "adjust_learning_rate":
            mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        elif decision.action == "switch_optimizer":
            payload = dict(decision.payload)
            optimizer = str(payload.pop("optimizer"))
            learning_rate = payload.pop("learning_rate", None)
            mutations.switch_optimizer(optimizer, learning_rate=learning_rate, **payload)
        elif decision.action == "set_data_curriculum":
            mutations.set_data_curriculum(difficulty_scale=float(decision.payload["difficulty_scale"]))

    def reflect(self, outcome: MutationOutcome) -> None:
        """Keep recent evidence and measure calibration of LLM confidence."""

        self._recent_outcomes.append(outcome)
        self._recent_outcomes = self._recent_outcomes[-20:]
        if self._predicted_confidence is not None:
            self._confidence_error_sum += abs(self._predicted_confidence - outcome.confidence)
            self._confidence_observations += 1
        super().reflect(outcome)

    def receive_memory_suggestions(self, suggestions: list[dict[str, Any]]) -> None:
        self._memory_suggestions = list(suggestions[-5:])
        super().receive_memory_suggestions(suggestions)

    @property
    def confidence_calibration_error(self) -> float | None:
        if self._confidence_observations == 0:
            return None
        return self._confidence_error_sum / self._confidence_observations

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "ask a bounded LLM advisor for safe training adjustments",
            "actions": sorted(self.allowed_actions),
            "trigger_every_steps": self.trigger_every_steps,
            "max_retries": self.max_retries,
            "token_budget": self.token_budget,
            "tokens_used": self._tokens_used,
            "min_call_interval": self.min_call_interval,
        }

    def _validate_advice(self, advice: Any) -> dict[str, Any] | None:
        if not isinstance(advice, dict):
            return None
        if not isinstance(advice.get("payload", {}), dict):
            return None
        action = advice.get("action", "none")
        if not isinstance(action, str):
            return None
        action = action.strip()
        if action in {"", "none"}:
            return None
        if action not in self.allowed_actions:
            return None
        validator = self._validators.get(action)
        if validator is None:
            return None
        return validator(advice)

    def _validate_adjust_learning_rate(self, advice: dict[str, Any]) -> dict[str, Any] | None:
        payload = advice.get("payload", {})
        learning_rate = self._bounded_lr(payload.get("learning_rate", advice.get("learning_rate")))
        if learning_rate is None:
            return None
        reason = self._reason(advice, "LLM advisor recommended a learning-rate adjustment")
        if reason is None:
            return None
        return {
            "action": "adjust_learning_rate",
            "reason": reason,
            "payload": {"learning_rate": learning_rate},
        }

    def _validate_switch_optimizer(self, advice: dict[str, Any]) -> dict[str, Any] | None:
        payload_raw = advice.get("payload", {})
        optimizer = payload_raw.get("optimizer", advice.get("optimizer"))
        if not isinstance(optimizer, str):
            return None
        name = optimizer.strip().lower()
        if name not in self.allowed_optimizers:
            return None
        reason = self._reason(advice, "LLM advisor recommended an optimizer switch")
        if reason is None:
            return None
        payload: dict[str, Any] = {"optimizer": name}
        lr_raw = payload_raw.get("learning_rate", advice.get("learning_rate"))
        if lr_raw is not None:
            bounded = self._bounded_lr(lr_raw)
            if bounded is None:
                return None
            payload["learning_rate"] = bounded
        return {"action": "switch_optimizer", "reason": reason, "payload": payload}

    def _validate_set_data_curriculum(self, advice: dict[str, Any]) -> dict[str, Any] | None:
        payload_raw = advice.get("payload", {})
        difficulty = payload_raw.get("difficulty_scale", advice.get("difficulty_scale"))
        if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)):
            return None
        difficulty = float(difficulty)
        if not isfinite(difficulty):
            return None
        if not self.min_difficulty_scale <= difficulty <= self.max_difficulty_scale:
            return None
        reason = self._reason(advice, "LLM advisor recommended a data curriculum change")
        if reason is None:
            return None
        return {
            "action": "set_data_curriculum",
            "reason": reason,
            "payload": {"difficulty_scale": difficulty},
        }

    def _bounded_lr(self, value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        learning_rate = float(value)
        if not isfinite(learning_rate):
            return None
        return min(self.max_lr, max(self.min_lr, learning_rate))

    @staticmethod
    def _reason(advice: dict[str, Any], default: str) -> str | None:
        reason = advice.get("reason", default)
        if not isinstance(reason, str):
            return None
        return reason

    def _messages(self, graph: Graph, state: TrainingState) -> list[LLMMessage]:
        payload = {
            "step": state.step,
            "status": state.status,
            "metrics": dict(state.metrics),
            "optimization": dict(state.optimization),
            "runtime": dict(state.runtime),
            "data": dict(state.data),
            "learning_rate": state.learning_rate,
            "graph": graph.snapshot(),
        }
        if self._recent_outcomes:
            payload["recent_outcomes"] = [
                {
                    "action": outcome.action,
                    "agent": outcome.agent_name,
                    "effect": round(outcome.causal_effect, 6),
                    "category": outcome.category,
                    "confidence": round(outcome.confidence, 4),
                    "reward": round(outcome.reward, 6),
                }
                for outcome in self._recent_outcomes[-5:]
            ]
        if self._memory_suggestions:
            payload["similar_experiment_suggestions"] = self._memory_suggestions[-3:]
        if self.confidence_calibration_error is not None:
            payload["confidence_calibration_error"] = round(self.confidence_calibration_error, 4)
        payload["rsi_instruction"] = (
            "If confidence is provided, use a number in [0,1]. Use historical outcomes as evidence, "
            "but never bypass action or numeric bounds."
        )
        allowed = ", ".join(["none", *sorted(self.allowed_actions)])
        return [
            LLMMessage(
                role="system",
                content=(
                    "Output one compact JSON object only. No reasoning, markdown, or prose. "
                    'Use {"action":"none"} or '
                    '{"action":"adjust_learning_rate","learning_rate":0.001,"reason":"short"}. '
                    f"Allowed actions: {allowed}."
                ),
            ),
            LLMMessage(role="user", content=json.dumps(payload, sort_keys=True)),
        ]

    @staticmethod
    def _confidence_from_advice(advice: Any) -> float | None:
        if not isinstance(advice, dict):
            return None
        value = advice.get("confidence")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
            return None
        return min(1.0, max(0.0, float(value)))
