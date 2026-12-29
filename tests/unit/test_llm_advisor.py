from __future__ import annotations

from typing import Any

import pytest

from wetrain import AgentDecision, Graph, GraphNode, LLMAdvisorAgent, MutationOutcome, TrainingState


class FakeLLMClient:
    def __init__(self, advice: Any) -> None:
        self.advice = advice
        self.calls = 0

    def complete_json(self, messages, *, temperature: float = 0.0):  # noqa: ANN001
        self.calls += 1
        return self.advice


class FakeMutations:
    def __init__(self, state: TrainingState) -> None:
        self.state = state
        self.learning_rates: list[float] = []
        self.switched: list[tuple[str, Any]] = []
        self.curricula: list[float] = []

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(value)

    def switch_optimizer(self, optimizer_name: str, *, learning_rate: Any = None, **kwargs: Any) -> str:
        self.switched.append((optimizer_name, learning_rate))
        return optimizer_name

    def set_data_curriculum(self, *, difficulty_scale: float) -> float:
        self.curricula.append(difficulty_scale)
        return difficulty_scale


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def state(step: int = 1) -> TrainingState:
    return TrainingState(
        step=step,
        status="running",
        metrics={"loss": 1.0},
        optimization={"learning_rate": 0.1},
        learning_rate=0.1,
    )


def test_llm_advisor_accepts_valid_learning_rate_advice() -> None:
    agent = LLMAdvisorAgent(
        client=FakeLLMClient(
            {
                "action": "adjust_learning_rate",
                "learning_rate": 0.05,
                "reason": "loss plateau",
            }
        )
    )

    decision = agent.decide(graph(), state())

    assert isinstance(decision, AgentDecision)
    assert decision.action == "adjust_learning_rate"
    assert decision.payload == {"learning_rate": 0.05}
    assert decision.reason == "loss plateau"


def test_llm_advisor_injects_recent_outcomes_and_calibration() -> None:
    agent = LLMAdvisorAgent(client=FakeLLMClient({"action": "none", "confidence": 0.8}))
    agent.reflect(
        MutationOutcome(
            action="adjust_learning_rate",
            agent_name=agent.name,
            applied_step=1,
            evaluated_step=2,
            metric_before=1.0,
            metric_after=0.8,
            trend_before=0.0,
            trend_after=-0.2,
            causal_effect=0.2,
            confidence=0.6,
            category="improved",
        )
    )
    messages = agent._messages(graph(), state())
    payload = __import__("json").loads(messages[1].content)
    assert payload["recent_outcomes"][0]["category"] == "improved"
    assert payload.get("confidence_calibration_error") is None
    agent._predicted_confidence = 0.8
    agent.reflect(
        MutationOutcome(
            action="adjust_learning_rate",
            agent_name=agent.name,
            applied_step=2,
            evaluated_step=3,
            metric_before=0.8,
            metric_after=0.7,
            trend_before=-0.2,
            trend_after=-0.1,
            causal_effect=0.1,
            confidence=0.6,
            category="improved",
        )
    )
    payload = __import__("json").loads(agent._messages(graph(), state())[1].content)
    assert payload["confidence_calibration_error"] == 0.2


def test_llm_advisor_rejects_malformed_advice_without_raising() -> None:
    agent = LLMAdvisorAgent(client=FakeLLMClient(["not", "an", "object"]))

    assert agent.decide(graph(), state()) is None


def test_llm_advisor_rejects_unknown_actions() -> None:
    agent = LLMAdvisorAgent(client=FakeLLMClient({"action": "switch_optimizer", "optimizer": "adamw"}))

    assert agent.decide(graph(), state()) is None


def test_llm_advisor_rejects_invalid_learning_rate_values() -> None:
    invalid_values = ["0.05", True, float("nan"), float("inf")]
    for value in invalid_values:
        agent = LLMAdvisorAgent(
            client=FakeLLMClient(
                {
                    "action": "adjust_learning_rate",
                    "learning_rate": value,
                    "reason": "bad value",
                }
            )
        )

        assert agent.decide(graph(), state()) is None


def test_llm_advisor_clamps_learning_rate_to_configured_bounds() -> None:
    agent = LLMAdvisorAgent(
        client=FakeLLMClient(
            {
                "action": "adjust_learning_rate",
                "learning_rate": 100.0,
                "reason": "try large lr",
            }
        ),
        min_lr=1e-4,
        max_lr=0.2,
    )

    decision = agent.decide(graph(), state())

    assert decision is not None
    assert decision.payload == {"learning_rate": 0.2}


def test_llm_advisor_allowed_actions_are_instance_owned() -> None:
    first = LLMAdvisorAgent(client=FakeLLMClient({"action": "none"}))
    second = LLMAdvisorAgent(client=FakeLLMClient({"action": "none"}), allowed_actions=[])

    first.allowed_actions.add("custom_action")

    assert first.allowed_actions == {"adjust_learning_rate", "custom_action"}
    assert second.allowed_actions == set()


def test_llm_advisor_default_allowed_actions_are_immutable() -> None:
    assert isinstance(LLMAdvisorAgent.default_allowed_actions, frozenset)


def test_llm_advisor_switch_optimizer_requires_whitelist() -> None:
    advice = {"action": "switch_optimizer", "optimizer": "adamw", "reason": "loss stuck"}
    blocked = LLMAdvisorAgent(client=FakeLLMClient(advice))
    assert blocked.decide(graph(), state()) is None  # not in allowed_actions by default

    unlocked = LLMAdvisorAgent(
        client=FakeLLMClient(advice),
        allowed_actions={"adjust_learning_rate", "switch_optimizer"},
    )
    decision = unlocked.decide(graph(), state())
    assert decision is not None
    assert decision.action == "switch_optimizer"
    assert decision.payload == {"optimizer": "adamw"}


def test_llm_advisor_switch_optimizer_rejects_unknown_optimizer() -> None:
    agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "switch_optimizer", "optimizer": "rmsprop", "reason": "x"}),
        allowed_actions={"switch_optimizer"},
    )
    assert agent.decide(graph(), state()) is None


def test_llm_advisor_switch_optimizer_bounds_optional_learning_rate() -> None:
    agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "switch_optimizer", "optimizer": "adam", "learning_rate": 99.0, "reason": "x"}),
        allowed_actions={"switch_optimizer"},
        max_lr=0.2,
    )
    decision = agent.decide(graph(), state())
    assert decision is not None
    assert decision.payload == {"optimizer": "adam", "learning_rate": 0.2}


def test_llm_advisor_set_data_curriculum_enforces_numeric_bounds() -> None:
    within = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "set_data_curriculum", "difficulty_scale": 2.0, "reason": "x"}),
        allowed_actions={"set_data_curriculum"},
        min_difficulty_scale=0.5,
        max_difficulty_scale=5.0,
    )
    decision = within.decide(graph(), state())
    assert decision is not None
    assert decision.payload == {"difficulty_scale": 2.0}

    out_of_bounds = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "set_data_curriculum", "difficulty_scale": 50.0, "reason": "x"}),
        allowed_actions={"set_data_curriculum"},
        min_difficulty_scale=0.5,
        max_difficulty_scale=5.0,
    )
    assert out_of_bounds.decide(graph(), state()) is None


def test_llm_advisor_apply_dispatches_unlocked_actions() -> None:
    training_state = state()
    switch_agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "switch_optimizer", "optimizer": "adamw", "reason": "x"}),
        allowed_actions={"switch_optimizer"},
    )
    switch_decision = switch_agent.decide(graph(), training_state)
    assert switch_decision is not None
    mutations = FakeMutations(training_state)
    switch_agent.apply(graph(), mutations, switch_decision)
    assert mutations.switched == [("adamw", None)]

    curriculum_agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "set_data_curriculum", "difficulty_scale": 1.5, "reason": "x"}),
        allowed_actions={"set_data_curriculum"},
    )
    curriculum_decision = curriculum_agent.decide(graph(), state(step=2))
    assert curriculum_decision is not None
    curriculum_mutations = FakeMutations(training_state)
    curriculum_agent.apply(graph(), curriculum_mutations, curriculum_decision)
    assert curriculum_mutations.curricula == [1.5]


def test_llm_advisor_prompt_lists_unlocked_actions() -> None:
    agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": "none"}),
        allowed_actions={"adjust_learning_rate", "switch_optimizer", "set_data_curriculum"},
    )
    system_prompt = agent._messages(graph(), state())[0].content
    assert "switch_optimizer" in system_prompt
    assert "set_data_curriculum" in system_prompt


def test_llm_advisor_uses_compact_json_only_prompt() -> None:
    agent = LLMAdvisorAgent(client=FakeLLMClient({"action": "none"}))

    messages = agent._messages(graph(), state())
    system_prompt = messages[0].content

    assert "compact JSON object only" in system_prompt
    assert "No reasoning" in system_prompt
    assert len(system_prompt) < 260


@pytest.mark.parametrize(
    "response",
    [
        {"action": "adjust_learning_rate", "learning_rate": 0.05},
        {"action": "none"},
        {"action": "unknown"},
        {"action": "adjust_learning_rate", "payload": None},
        TimeoutError("local timeout"),
    ],
)
def test_request_cooldown_covers_all_outcomes(monkeypatch, response) -> None:
    from unittest.mock import Mock

    clock = [0.0]  # The first call must work even before one cooldown of uptime.
    monkeypatch.setattr("wetrain.agents.llm.time.monotonic", lambda: clock[0])
    client = Mock()
    if isinstance(response, Exception):
        client.complete_json.side_effect = response
        attempts = 3
    else:
        client.complete_json.return_value = response
        attempts = 1
    agent = LLMAdvisorAgent(client=client, min_call_interval=60, max_retries=2, retry_base_delay=0)
    agent.decide(graph(), state(1))
    for step in range(2, 6):
        assert agent.decide(graph(), state(step)) is None
    assert client.complete_json.call_count == attempts
    clock[0] = 59.999
    agent.decide(graph(), state(6))
    assert client.complete_json.call_count == attempts
    clock[0] = 60.0
    agent.decide(graph(), state(7))
    assert client.complete_json.call_count == 2 * attempts


def test_cooldown_starts_after_request_completion(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("wetrain.agents.llm.time.monotonic", lambda: clock[0])

    class SlowClient(FakeLLMClient):
        def complete_json(self, messages, *, temperature=0.0):
            clock[0] += 120.0
            return super().complete_json(messages, temperature=temperature)

    client = SlowClient({"action": "none"})
    agent = LLMAdvisorAgent(client=client, min_call_interval=60)
    agent.decide(graph(), state(1))
    agent.decide(graph(), state(2))
    assert client.calls == 1
    clock[0] = 180.0
    agent.decide(graph(), state(3))
    assert client.calls == 2


@pytest.mark.parametrize("action", ["adjust_learning_rate", "switch_optimizer", "set_data_curriculum"])
@pytest.mark.parametrize("payload", [None, [], "not-an-object", 7])
def test_nonobject_payload_is_rejected_without_agent_error(action, payload) -> None:
    from wetrain import GenericTrainingBridge, Goal

    client = FakeLLMClient({"action": action, "payload": payload})
    agent = LLMAdvisorAgent(client=client, allowed_actions={action}, max_retries=0)
    assert agent.decide(graph(), state()) is None
    bridge = GenericTrainingBridge("invalid-advice", graph(), Goal(max_steps=10), agents=[agent])
    result = bridge.observe_step(step=2, metrics={"loss": 1.0}, save_checkpoint=False)
    assert not result.mutations
    assert not bridge.state.diagnostics.get("agent_errors")
    assert bridge.state.learning_rate == 0.1


@pytest.mark.parametrize(
    "action,field,value",
    [
        ("adjust_learning_rate", "learning_rate", False),
        ("switch_optimizer", "optimizer", ""),
        ("set_data_curriculum", "difficulty_scale", False),
    ],
)
def test_invalid_nested_value_cannot_fall_back_to_valid_flat_value(action, field, value) -> None:
    flat = {"learning_rate": 0.05, "optimizer": "adam", "difficulty_scale": 1.0}
    agent = LLMAdvisorAgent(
        client=FakeLLMClient({"action": action, field: flat[field], "payload": {field: value}}),
        allowed_actions={action},
    )
    assert agent.decide(graph(), state()) is None


@pytest.mark.parametrize(
    "config",
    [
        {"trigger_every_steps": 0},
        {"trigger_every_steps": True},
        {"trigger_every_steps": 1.5},
        {"min_lr": 0},
        {"min_lr": 0.2, "max_lr": 0.1},
        {"max_lr": float("inf")},
        {"min_difficulty_scale": 0},
        {"min_difficulty_scale": 2, "max_difficulty_scale": 1},
        {"max_retries": 0.5},
        {"max_retries": True},
        {"token_budget": -1},
        {"token_budget": 1.5},
        {"token_budget": True},
        {"retry_base_delay": float("nan")},
        {"min_call_interval": float("inf")},
    ],
)
def test_invalid_advisor_configuration_fails_during_construction(config) -> None:
    with pytest.raises(ValueError):
        LLMAdvisorAgent(**config)


def test_negative_retry_limits_and_delays_keep_zero_clamping() -> None:
    agent = LLMAdvisorAgent(max_retries=-1, retry_base_delay=-1, min_call_interval=-1)

    assert agent.max_retries == 0
    assert agent.retry_base_delay == 0
    assert agent.min_call_interval == 0


def test_falsey_injected_client_is_preserved() -> None:
    class FalseyClient(FakeLLMClient):
        def __bool__(self) -> bool:
            return False

    client = FalseyClient({"action": "none"})
    agent = LLMAdvisorAgent(client=client)

    assert agent.client is client
    assert agent.decide(graph(), state()) is None
    assert client.calls == 1
