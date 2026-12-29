"""Tests for the WeTrain FastAPI server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import wetrain
from wetrain.server import app

pytestmark = pytest.mark.server

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == wetrain.__version__  # 跟随包版本，避免漂移
    assert data["experiments_active"] == 0


def test_create_experiment() -> None:
    payload = {
        "experiment_name": "test-exp",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
        "agents": [{"type": "AdaptiveLRAgent", "patience": 3}],
    }
    response = client.post("/experiments", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["experiment_name"] == "test-exp"
    assert data["status"] == "initialized"
    assert data["primary_metric"] == "loss"


def test_create_experiment_rejects_duplicate_name() -> None:
    from wetrain.server.app import _experiments

    name = f"duplicate-exp-{len(_experiments)}"
    payload = {
        "experiment_name": name,
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
    }
    first = client.post("/experiments", json=payload)
    original = _experiments[name]
    second = client.post("/experiments", json=payload)

    assert first.status_code == 200
    assert second.status_code == 409
    assert _experiments[name] is original
    assert client.delete(f"/experiments/{name}").status_code == 200


@pytest.mark.parametrize(
    "agent_config",
    [
        {"type": "NotAnAgent"},
        {"type": "AdaptiveLRAgent", "patience": 3, "patiense": 4},
        {"type": "LLMAdvisorAgent", "trigger_every_steps": 0},
    ],
)
def test_create_experiment_rejects_unknown_or_invalid_agent_config(agent_config) -> None:
    from wetrain.server.app import _experiments

    name = f"invalid-agent-{agent_config['type']}-{len(_experiments)}"
    response = client.post(
        "/experiments",
        json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
            "agents": [agent_config],
        },
    )

    assert response.status_code == 422
    assert name not in _experiments


@pytest.mark.parametrize(
    ("agent_config", "expected_type"),
    [
        ({"type": "AdaptiveLRAgent", "patience": 2}, "AdaptiveLRAgent"),
        ({"type": "WarmupLRAgent", "warmup_steps": 3}, "WarmupLRAgent"),
        ({"type": "GradientHealthAgent", "max_gradient_norm": 10.0}, "GradientHealthAgent"),
        ({"type": "EarlyStoppingAgent", "patience": 4}, "EarlyStoppingAgent"),
        ({"type": "MemoryAgent"}, "MemoryAgent"),
        ({"type": "ReportAgent"}, "ReportAgent"),
    ],
)
def test_create_experiment_instantiates_allowlisted_agents(agent_config, expected_type) -> None:
    from wetrain.server.app import _experiments

    name = f"allowlisted-agent-{expected_type}-{len(_experiments)}"
    response = client.post(
        "/experiments",
        json={
            "experiment_name": name,
            "goal": {"primary_metric": "validation_accuracy", "direction": "max", "max_steps": 10},
            "agents": [agent_config],
        },
    )
    assert response.status_code == 200, response.text
    agent = _experiments[name].agents[0]
    assert type(agent).__name__ == expected_type
    if expected_type == "EarlyStoppingAgent":
        assert agent.metric == "validation_accuracy"
        assert agent.direction == "max"
    assert client.delete(f"/experiments/{name}").status_code == 200


def test_registered_agent_factory_is_safe_and_usable_through_rest() -> None:
    from wetrain.agents import AgentDecision, BaseAgent
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    class GoalProbeAgent(BaseAgent):
        name = "goal-probe-agent"

        def __init__(self, scale: float, goal) -> None:
            self.scale = scale
            self.factory_goal = goal
            self.observed_goal = None

        def decide_with_goal(self, graph, state, goal):
            self.observed_goal = (goal.primary_metric, goal.direction)
            return AgentDecision(
                "adjust_learning_rate",
                "domain-specific validation policy",
                {"learning_rate": 0.1 / self.scale},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    agent_type = "tests.goal_probe_agent"
    register_agent_factory(
        agent_type,
        lambda options, goal: GoalProbeAgent(options["scale"], goal),
        fields={"scale"},
    )
    name = f"custom-agent-{len(_experiments)}"
    try:
        catalog = {item["name"]: item["fields"] for item in client.get("/agent-types").json()}
        assert catalog[agent_type] == ["scale"]

        invalid = client.post("/experiments", json={
            "experiment_name": name,
            "goal": {"primary_metric": "validation_accuracy", "direction": "max", "max_steps": 5},
            "agents": [{"type": agent_type, "scale": 2.0, "unexpected": True}],
        })
        assert invalid.status_code == 422
        assert name not in _experiments

        created = client.post("/experiments", json={
            "experiment_name": name,
            "goal": {"primary_metric": "validation_accuracy", "direction": "max", "max_steps": 5},
            "agents": [{"type": agent_type, "scale": 2.0}],
            "interventions": {
                "type": "learning_rate",
                "max_calls": 1,
                "cooldown_steps": 0,
                "min_lr": 0.001,
                "max_lr": 0.2,
            },
        })
        assert created.status_code == 200, created.text
        bridge = _experiments[name]
        agent = bridge.agents[0]
        assert isinstance(agent, GoalProbeAgent)
        assert agent.scale == 2.0
        assert agent.factory_goal is not bridge.goal

        stepped = client.post(f"/experiments/{name}/steps", json={
            "step": 1,
            "metrics": {"validation_accuracy": 0.5},
            "optimization": {"learning_rate": 0.1},
        })
        assert stepped.status_code == 200, stepped.text
        assert agent.observed_goal == ("validation_accuracy", "max")
        assert bridge.state.learning_rate == pytest.approx(0.05)
        assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    finally:
        if name in _experiments:
            client.delete(f"/experiments/{name}")
        assert unregister_agent_factory(agent_type)


def test_agent_factory_registry_rejects_shadowing_duplicates_and_invalid_agents() -> None:
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    with pytest.raises(ValueError, match="reserved"):
        register_agent_factory("AdaptiveLRAgent", lambda options, goal: object())

    agent_type = "tests.invalid_factory_result"
    register_agent_factory(agent_type, lambda options, goal: object())
    name = f"invalid-factory-result-{len(_experiments)}"
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_agent_factory(agent_type, lambda options, goal: object())
        response = client.post("/experiments", json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "max_steps": 5},
            "agents": [{"type": agent_type}],
        })
        assert response.status_code == 422
        assert "must implement callable methods" in response.json()["detail"]
        assert name not in _experiments
    finally:
        assert unregister_agent_factory(agent_type)


def test_rest_experiment_can_choose_allowlisted_multi_agent_coordination() -> None:
    from wetrain.agents import AgentDecision, BaseAgent
    from wetrain.orchestration.coordination import MergeSameActionStrategy
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    class FixedLearningRateAgent(BaseAgent):
        name = "fixed-learning-rate-agent"

        def __init__(self, learning_rate: float) -> None:
            self.learning_rate = learning_rate

        def decide(self, graph, state):
            return AgentDecision(
                "adjust_learning_rate",
                "REST configured multi-Agent merge test",
                {"learning_rate": self.learning_rate},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    agent_type = "tests.fixed_learning_rate_agent"
    register_agent_factory(
        agent_type,
        lambda options, goal: FixedLearningRateAgent(options["learning_rate"]),
        fields={"learning_rate"},
    )
    name = f"merged-agents-{len(_experiments)}"
    try:
        response = client.post(
            "/experiments",
            json={
                "experiment_name": name,
                "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 3},
                "agents": [
                    {"type": agent_type, "learning_rate": 0.08},
                    {"type": agent_type, "learning_rate": 0.04},
                ],
                "interventions": {
                    "max_calls": 1,
                    "cooldown_steps": 0,
                    "min_lr": 0.001,
                    "max_lr": 0.2,
                },
                "coordination": {"strategy": "merge_same_action"},
            },
        )
        assert response.status_code == 200, response.text
        bridge = _experiments[name]
        assert isinstance(bridge.agent_coordinator.strategy, MergeSameActionStrategy)

        stepped = client.post(
            f"/experiments/{name}/steps",
            json={
                "step": 1,
                "metrics": {"loss": 0.5},
                "optimization": {"learning_rate": 0.1},
            },
        )
        assert stepped.status_code == 200, stepped.text
        assert bridge.state.learning_rate == pytest.approx(0.06)
        assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    finally:
        if name in _experiments:
            client.delete(f"/experiments/{name}")
        assert unregister_agent_factory(agent_type)


@pytest.mark.parametrize(
    "coordination",
    [
        {"strategy": "execute_python", "source": "..."},
        {"strategy": "merge_same_action", "unknown_option": True},
        {"strategy": "merge_same_action", "min_priority": 0.5},
        {"strategy": "defer_low_priority", "min_priority": True},
        {"strategy": "defer_low_priority", "min_priority": -0.01},
        {"strategy": "defer_low_priority", "min_priority": 1.01},
        {"strategy": "defer_low_priority", "defer_ratio": 0.5},
    ],
)
def test_rest_coordination_config_rejects_unknown_or_invalid_options(coordination) -> None:
    from wetrain.server.app import _experiments

    name = f"invalid-coordination-{len(_experiments)}"
    response = client.post(
        "/experiments",
        json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "max_steps": 3},
            "coordination": coordination,
        },
    )

    assert response.status_code == 422
    assert name not in _experiments


def test_rest_coordination_config_defaults_to_priority_wins() -> None:
    from wetrain.orchestration.coordination import PriorityWinsStrategy
    from wetrain.server.app import _experiments

    name = f"priority-agents-{len(_experiments)}"
    response = client.post(
        "/experiments",
        json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "max_steps": 3},
            "coordination": {},
        },
    )
    try:
        assert response.status_code == 200, response.text
        assert isinstance(_experiments[name].agent_coordinator.strategy, PriorityWinsStrategy)
    finally:
        if name in _experiments:
            assert client.delete(f"/experiments/{name}").status_code == 200


@pytest.mark.parametrize("min_priority", [float("nan"), float("inf")])
def test_rest_coordination_model_rejects_non_finite_priority_thresholds(min_priority: float) -> None:
    from pydantic import ValidationError

    from wetrain.server.models import CoordinationConfig

    with pytest.raises(ValidationError):
        CoordinationConfig(strategy="defer_low_priority", min_priority=min_priority)


def test_rest_defer_strategy_withholds_low_priority_agents_with_auditable_reason() -> None:
    from wetrain.agents import AgentDecision, BaseAgent
    from wetrain.orchestration.coordination import DeferLowPriorityStrategy
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    class FixedLearningRateAgent(BaseAgent):
        name = "fixed-learning-rate-agent"

        def __init__(self, learning_rate: float) -> None:
            self.learning_rate = learning_rate

        def decide(self, graph, state):
            return AgentDecision(
                "adjust_learning_rate",
                "REST configured minimum-priority test",
                {"learning_rate": self.learning_rate},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    agent_type = "tests.minimum_priority_learning_rate_agent"
    register_agent_factory(
        agent_type,
        lambda options, goal: FixedLearningRateAgent(options["learning_rate"]),
        fields={"learning_rate"},
    )
    name = f"deferred-agents-{len(_experiments)}"
    try:
        response = client.post(
            "/experiments",
            json={
                "experiment_name": name,
                "goal": {"primary_metric": "loss", "max_steps": 3},
                "agents": [
                    {"type": agent_type, "learning_rate": 0.08},
                    {"type": agent_type, "learning_rate": 0.04},
                ],
                "interventions": {"max_calls": 1, "cooldown_steps": 0},
                "supervisor": {"auto_approve": []},
                "coordination": {"strategy": "defer_low_priority", "min_priority": 0.8},
            },
        )
        assert response.status_code == 200, response.text
        bridge = _experiments[name]
        assert isinstance(bridge.agent_coordinator.strategy, DeferLowPriorityStrategy)
        assert bridge.agent_coordinator.strategy.min_priority == pytest.approx(0.8)

        stepped = client.post(
            f"/experiments/{name}/steps",
            json={
                "step": 1,
                "metrics": {"loss": 0.5},
                "optimization": {"learning_rate": 0.1},
            },
        )

        assert stepped.status_code == 200, stepped.text
        assert bridge.state.learning_rate == pytest.approx(0.1)
        assert bridge.intervention_tracker.counts == {}
        diagnostic = bridge.state.diagnostics["runtime_coordination"]["deferral_reasons"][0]
        assert diagnostic["reason"] == "priority_below_minimum"
        assert diagnostic["minimum_priority"] == pytest.approx(0.8)
        assert diagnostic["highest_priority"] == pytest.approx(0.7)
        assert len(diagnostic["deferred"]) == 2
        assert diagnostic["phase"] == "approval_candidates"
        assert bridge.supervisor.pending_reviews == {}
        policy_event = next(event for event in bridge.event_log.events if event.kind == "agent_defer_policy")
        assert policy_event.payload["reason"] == "priority_below_minimum"
        assert policy_event.payload["minimum_priority"] == pytest.approx(0.8)
        assert policy_event.payload["phase"] == "approval_candidates"
    finally:
        if name in _experiments:
            client.delete(f"/experiments/{name}")
        assert unregister_agent_factory(agent_type)


def test_registered_agent_factory_does_not_block_health_requests() -> None:
    from wetrain.agents import BaseAgent
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    entered = Event()
    release = Event()

    class NoopAgent(BaseAgent):
        name = "slow-factory-agent"

        def apply(self, graph, mutations, decision) -> None:
            raise AssertionError("This test agent never emits a decision")

    def slow_factory(options, goal):
        entered.set()
        release.wait(timeout=5)
        return NoopAgent()

    agent_type = "tests.slow_factory_agent"
    register_agent_factory(agent_type, slow_factory)
    name = "slow-custom-agent-factory"
    with TestClient(app) as api:
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                create = workers.submit(
                    api.post,
                    "/experiments",
                    json={
                        "experiment_name": name,
                        "goal": {"primary_metric": "loss", "max_steps": 5},
                        "agents": [{"type": agent_type}],
                    },
                )
                assert entered.wait(timeout=2)
                try:
                    health = workers.submit(api.get, "/health")
                    assert health.result(timeout=2).status_code == 200
                finally:
                    release.set()
                assert create.result(timeout=5).status_code == 200
        finally:
            release.set()
            if name in _experiments:
                api.delete(f"/experiments/{name}")
            assert unregister_agent_factory(agent_type)


def test_concurrent_custom_agent_experiment_creation_reserves_the_name() -> None:
    from wetrain.agents import BaseAgent
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    factory_entered = Event()
    release_factory = Event()

    class NoopAgent(BaseAgent):
        name = "duplicate-custom-factory-agent"

        def apply(self, graph, mutations, decision) -> None:
            raise AssertionError("This test agent never emits a decision")

    def coordinated_factory(options, goal):
        factory_entered.set()
        release_factory.wait(timeout=5)
        return NoopAgent()

    agent_type = "tests.concurrent_factory_agent"
    register_agent_factory(agent_type, coordinated_factory)
    name = f"concurrent-custom-agent-{len(_experiments)}"
    payload = {
        "experiment_name": name,
        "goal": {"primary_metric": "loss", "max_steps": 5},
        "agents": [{"type": agent_type}],
    }
    with TestClient(app) as api:
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(api.post, "/experiments", json=payload)
                assert factory_entered.wait(timeout=2)
                second = workers.submit(api.post, "/experiments", json=payload)
                assert second.result(timeout=2).status_code == 409
                release_factory.set()
                assert first.result(timeout=5).status_code == 200
            assert name in _experiments
        finally:
            release_factory.set()
            if name in _experiments:
                api.delete(f"/experiments/{name}")
            assert unregister_agent_factory(agent_type)


def test_rest_llm_advisor_applies_only_through_intervention_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from wetrain.agents import LLMAdvisorAgent
    from wetrain.server.app import _experiments

    monkeypatch.setenv("WETRAIN_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("WETRAIN_LLM_MODEL", "rest-test-model")
    name = f"rest-llm-advisor-{len(_experiments)}"
    response = client.post(
        "/experiments",
        json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
            "agents": [{"type": "LLMAdvisorAgent", "max_retries": 0, "min_call_interval": 0}],
            "interventions": {"max_calls": 1, "cooldown_steps": 0, "min_lr": 0.001, "max_lr": 0.2},
        },
    )
    assert response.status_code == 200, response.text
    bridge = _experiments[name]
    advisor = bridge.agents[0]
    assert isinstance(advisor, LLMAdvisorAgent)
    assert advisor.client.config.base_url == "http://127.0.0.1:11434/v1"
    assert advisor.client.config.model == "rest-test-model"
    monkeypatch.setattr(
        advisor.client,
        "complete_json",
        lambda messages, *, temperature=0.0: {
            "action": "adjust_learning_rate", "learning_rate": 0.05, "reason": "test suggestion",
        },
    )

    try:
        result = client.post(
            f"/experiments/{name}/steps",
            json={"step": 1, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1}},
        )
        assert result.status_code == 200, result.text
        assert result.json()["last_mutation"]["action"] == "set_learning_rate"
        assert bridge.state.learning_rate == pytest.approx(0.05)
        assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    finally:
        client.delete(f"/experiments/{name}")


def test_observe_step_does_not_block_event_loop_and_serializes_same_experiment() -> None:
    import time

    from wetrain import BaseAgent
    from wetrain.server.app import _experiments

    name = f"blocking-agent-{len(_experiments)}"
    entered_first = Event()
    entered_second = Event()
    release_first = Event()
    observed_steps: list[int] = []

    class BlockingAgent(BaseAgent):
        name = "blocking-test-agent"

        def decide(self, graph, state):
            observed_steps.append(state.step)
            if state.step == 1:
                entered_first.set()
                release_first.wait(timeout=5)
            elif state.step == 2:
                entered_second.set()
            return None

        def apply(self, graph, mutations, decision):
            raise AssertionError("This test agent never emits a decision")

    with TestClient(app) as api:
        create = api.post(
            "/experiments",
            json={"experiment_name": name, "goal": {"primary_metric": "loss", "max_steps": 10}},
        )
        assert create.status_code == 200, create.text
        _experiments[name].agents = [BlockingAgent()]
        step_url = f"/experiments/{name}/steps"
        with ThreadPoolExecutor(max_workers=3) as workers:
            first = workers.submit(api.post, step_url, json={"step": 1, "metrics": {"loss": 1.0}})
            assert entered_first.wait(timeout=2)
            second = workers.submit(api.post, step_url, json={"step": 2, "metrics": {"loss": 0.9}})
            health = workers.submit(api.get, "/health")
            try:
                assert health.result(timeout=2).status_code == 200
                time.sleep(0.1)
                assert not entered_second.is_set()
            finally:
                release_first.set()
            first_response = first.result(timeout=5)
            second_response = second.result(timeout=5)
            assert first_response.status_code == 200
            assert second_response.status_code == 200
            assert first_response.json()["step"] == 1
            assert second_response.json()["step"] == 2
        assert observed_steps == [1, 2]
        assert api.delete(f"/experiments/{name}").status_code == 200


def test_get_experiment_not_found() -> None:
    response = client.get("/experiments/non-existent")
    assert response.status_code == 404


def test_observe_step() -> None:
    create_payload = {
        "experiment_name": "observe-test",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 5},
    }
    client.post("/experiments", json=create_payload)

    step_payload = {"step": 1, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1}}
    response = client.post("/experiments/observe-test/steps", json=step_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["step"] == 1
    assert data["status"] == "running"
    assert data["should_stop"] is False


def test_finish_experiment() -> None:
    create_payload = {
        "experiment_name": "finish-test",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 3},
    }
    client.post("/experiments", json=create_payload)

    for i in range(1, 4):
        client.post("/experiments/finish-test/steps", json={"step": i, "metrics": {"loss": 1.0 - i * 0.2}})

    response = client.post("/experiments/finish-test/finish")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in {"goal_reached", "max_steps_reached"}


def test_delete_experiment() -> None:
    create_payload = {
        "experiment_name": "delete-test",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
    }
    client.post("/experiments", json=create_payload)

    response = client.delete("/experiments/delete-test")
    assert response.status_code == 200
    assert response.json()["deleted"] is True

    response = client.get("/experiments/delete-test")
    assert response.status_code == 404


@pytest.mark.torch
def test_spec_run_endpoint() -> None:
    pytest.importorskip("torch")
    payload = {
        "spec": {
            "experiment_name": "api-spec-test",
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 5},
            "model": {"module_type": "Linear", "init_kwargs": {"in_features": 2, "out_features": 1}},
            "optimizer": {"optimizer_type": "AdamW", "init_kwargs": {"lr": 0.01}},
            "loss": {"loss_type": "MSELoss"},
            "dataset": {
                "dataset_type": "TensorDataset",
                "tensors": {
                    "inputs": {"values": [[1.0, 2.0], [3.0, 4.0]], "dtype": "float32"},
                    "targets": {"values": [[1.0], [2.0]], "dtype": "float32"},
                },
                "batch_size": 2,
            },
            "execution": {"mode": "local"},
            "runtime": {"device": "cpu"},
            "artifacts": {"root": "artifacts"},
        }
    }
    response = client.post("/spec/run", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in {"running", "max_steps_reached", "goal_reached"}


@pytest.mark.torch
@pytest.mark.parametrize("execution_spec", [None, {"mode": "single", "world_size": 1}])
def test_autotrain_endpoint_runs_with_requested_components(
    tmp_path, monkeypatch: pytest.MonkeyPatch, execution_spec: dict[str, object] | None
) -> None:
    pytest.importorskip("torch")
    import wetrain.ops.spec_runner as spec_runner

    monkeypatch.chdir(tmp_path)
    built_optimizers = []
    candidate_lrs = []
    built_schedulers = []
    run_configs = []
    original_optimizer_builder = spec_runner.build_optimizer_from_parameters
    original_scheduler_builder = spec_runner.build_scheduler_from_spec
    import wetrain.autotrain as autotrain

    original_autotrain_runner = autotrain.run_torch_autotrain

    def record_optimizer(*args, **kwargs):
        optimizer = original_optimizer_builder(*args, **kwargs)
        built_optimizers.append(optimizer)
        candidate_lrs.append(optimizer.param_groups[0]["lr"])
        return optimizer

    def record_scheduler(*args, **kwargs):
        scheduler = original_scheduler_builder(*args, **kwargs)
        built_schedulers.append(scheduler)
        return scheduler

    def record_autotrain_run(**kwargs):
        run_configs.append(kwargs["config"])
        return original_autotrain_runner(**kwargs)

    monkeypatch.setattr(spec_runner, "build_optimizer_from_parameters", record_optimizer)
    monkeypatch.setattr(spec_runner, "build_scheduler_from_spec", record_scheduler)
    monkeypatch.setattr(autotrain, "run_torch_autotrain", record_autotrain_run)

    payload = {
        "name": "api-autotrain-components",
        "device": "cpu",
        "max_steps": 2,
        "candidate_learning_rates": [0.03],
        "model_spec": {
            "module_type": "Linear",
            "init_kwargs": {"in_features": 1, "out_features": 1},
        },
        "optimizer_spec": {
            "optimizer_type": "SGD",
            "init_kwargs": {"lr": 0.9, "momentum": 0.2},
        },
        "loss_spec": {"loss_type": "MSELoss"},
        "dataset_spec": {
            "dataset_type": "TensorDataset",
            "tensors": {"inputs": [[1.0], [2.0]], "targets": [[2.0], [4.0]]},
            "batch_size": 2,
        },
        "scheduler_spec": {
            "scheduler_type": "StepLR",
            "init_kwargs": {"step_size": 1, "gamma": 0.5},
        },
    }
    if execution_spec is not None:
        payload["execution_spec"] = execution_spec

    response = client.post("/autotrain", json=payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["report"]["passed"] is True
    assert body["best_run"] is not None
    assert body["runtime_results"]
    assert built_optimizers
    assert all(type(optimizer).__name__ == "SGD" for optimizer in built_optimizers)
    assert all(lr == pytest.approx(0.03) for lr in candidate_lrs)
    assert all(optimizer.param_groups[0]["momentum"] == pytest.approx(0.2) for optimizer in built_optimizers)
    assert built_schedulers
    assert all(type(scheduler).__name__ == "StepLR" for scheduler in built_schedulers)
    assert all(scheduler.gamma == pytest.approx(0.5) for scheduler in built_schedulers)
    assert max(scheduler.last_epoch for scheduler in built_schedulers) >= 1
    assert run_configs[0].adaptive_lr_patience is None


@pytest.mark.torch
def test_autotrain_endpoint_rejects_unsupported_component_specs(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    response = client.post(
        "/autotrain",
        json={
            "name": "api-autotrain-invalid",
            "device": "cpu",
            "model_spec": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
            "optimizer_spec": {"optimizer_type": "UnsupportedOptimizer", "init_kwargs": {"lr": 0.01}},
            "loss_spec": {"loss_type": "MSELoss"},
            "dataset_spec": {
                "dataset_type": "TensorDataset",
                "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
            },
        },
    )

    assert response.status_code == 422
    assert "Unsupported optimizer type" in response.json()["detail"]


@pytest.mark.torch
@pytest.mark.parametrize(
    "execution_spec",
    [{"mode": "ddp"}, {"world_size": 2}, {"mode": "invalid"}, {"backend": "jax"}],
)
def test_autotrain_endpoint_rejects_unsupported_execution_specs(
    tmp_path, monkeypatch: pytest.MonkeyPatch, execution_spec: dict[str, int | str]
) -> None:
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    response = client.post(
        "/autotrain",
        json={
            "name": "api-autotrain-distributed",
            "device": "cpu",
            "execution_spec": execution_spec,
            "model_spec": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
            "optimizer_spec": {"optimizer_type": "SGD", "init_kwargs": {"lr": 0.01}},
            "loss_spec": {"loss_type": "MSELoss"},
            "dataset_spec": {
                "dataset_type": "TensorDataset",
                "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
            },
        },
    )

    assert response.status_code == 422
    assert "single-process" in response.json()["detail"]


@pytest.mark.torch
@pytest.mark.parametrize("lr_agent_config", [{"warmup_steps": 1}, {"gradient_max_norm": 1.0}])
def test_autotrain_endpoint_rejects_scheduler_lr_agent_conflicts(
    tmp_path, monkeypatch: pytest.MonkeyPatch, lr_agent_config: dict[str, float | int]
) -> None:
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    response = client.post(
        "/autotrain",
        json={
            "name": "api-autotrain-policy-conflict",
            "device": "cpu",
            **lr_agent_config,
            "model_spec": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
            "optimizer_spec": {"optimizer_type": "SGD", "init_kwargs": {"lr": 0.01}},
            "loss_spec": {"loss_type": "MSELoss"},
            "dataset_spec": {
                "dataset_type": "TensorDataset",
                "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
            },
            "scheduler_spec": {
                "scheduler_type": "StepLR",
                "init_kwargs": {"step_size": 1, "gamma": 0.5},
            },
        },
    )

    assert response.status_code == 422
    assert "scheduler_spec cannot be combined" in response.json()["detail"]


@pytest.mark.torch
def test_training_routes_keep_event_loop_responsive_and_serialize_jobs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time

    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    import wetrain.autotrain as autotrain
    import wetrain.ops.spec_runner as spec_runner
    from wetrain.server.app import run_autotrain, run_spec_endpoint
    from wetrain.server.models import AutoTrainRequest, SpecRunRequest

    active_jobs = 0
    max_active_jobs = 0
    active_lock = threading.Lock()
    original_spec_runner = spec_runner.run_spec
    original_autotrain_runner = autotrain.run_torch_autotrain

    def begin_job() -> None:
        nonlocal active_jobs, max_active_jobs
        with active_lock:
            active_jobs += 1
            max_active_jobs = max(max_active_jobs, active_jobs)

    def end_job() -> None:
        nonlocal active_jobs
        with active_lock:
            active_jobs -= 1

    def delayed_spec_runner(spec):
        begin_job()
        try:
            time.sleep(0.05)
            return original_spec_runner(spec)
        finally:
            end_job()

    def delayed_autotrain_runner(**kwargs):
        begin_job()
        try:
            time.sleep(0.05)
            return original_autotrain_runner(**kwargs)
        finally:
            end_job()

    monkeypatch.setattr(spec_runner, "run_spec", delayed_spec_runner)
    monkeypatch.setattr(autotrain, "run_torch_autotrain", delayed_autotrain_runner)

    def spec_request() -> SpecRunRequest:
        return SpecRunRequest(
            spec={
                "experiment_name": "api-responsive-spec",
                "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 1},
                "model": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
                "optimizer": {"optimizer_type": "SGD", "init_kwargs": {"lr": 0.01}},
                "loss": {"loss_type": "MSELoss"},
                "dataset": {
                    "dataset_type": "TensorDataset",
                    "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
                },
                "execution": {"mode": "single"},
                "runtime": {"device": "cpu"},
                "artifacts": {
                    "root": "artifacts",
                    "enable_checkpoints": False,
                    "enable_memory": False,
                },
            }
        )

    def autotrain_request() -> AutoTrainRequest:
        return AutoTrainRequest(
            name="api-responsive-autotrain",
            device="cpu",
            max_steps=1,
            candidate_learning_rates=[0.01],
            model_spec={"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
            optimizer_spec={"optimizer_type": "SGD", "init_kwargs": {"lr": 0.01}},
            loss_spec={"loss_type": "MSELoss"},
            dataset_spec={
                "dataset_type": "TensorDataset",
                "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
            },
        )

    async def run_concurrent_requests():
        heartbeat = asyncio.create_task(asyncio.sleep(0.01))
        await asyncio.sleep(0)
        responses = await asyncio.gather(
            run_spec_endpoint(spec_request()),
            run_spec_endpoint(spec_request()),
            run_autotrain(autotrain_request()),
            run_autotrain(autotrain_request()),
        )
        heartbeat_completed_before_training_returned = heartbeat.done()
        await heartbeat
        return responses, heartbeat_completed_before_training_returned

    responses, heartbeat_completed = asyncio.run(run_concurrent_requests())

    assert len(responses) == 4
    assert all(response.status in {"running", "goal_reached", "max_steps_reached"} for response in responses[:2])
    assert all(response.report["passed"] for response in responses[2:])
    assert heartbeat_completed is True
    assert max_active_jobs == 1


@pytest.mark.torch
def test_health_http_request_is_served_during_spec_training(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time

    httpx = pytest.importorskip("httpx")
    pytest.importorskip("torch")
    import wetrain.ops.spec_runner as spec_runner
    from wetrain.server.app import app

    monkeypatch.chdir(tmp_path)
    started = threading.Event()
    original_runner = spec_runner.run_spec

    def delayed_runner(spec):
        started.set()
        time.sleep(0.25)
        return original_runner(spec)

    monkeypatch.setattr(spec_runner, "run_spec", delayed_runner)
    payload = {
        "experiment_name": "api-http-health-during-training",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 1},
        "model": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
        "optimizer": {"optimizer_type": "SGD", "init_kwargs": {"lr": 0.01}},
        "loss": {"loss_type": "MSELoss"},
        "dataset": {
            "dataset_type": "TensorDataset",
            "tensors": {"inputs": [[1.0]], "targets": [[1.0]]},
        },
        "execution": {"mode": "single"},
        "runtime": {"device": "cpu"},
        "artifacts": {
            "root": "artifacts",
            "enable_checkpoints": False,
            "enable_memory": False,
        },
    }

    async def send_requests():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            training_task = asyncio.create_task(async_client.post("/spec/run", json={"spec": payload}))
            assert await asyncio.to_thread(started.wait, 2.0)
            training_was_active_at_health_request = not training_task.done()
            health_response = await async_client.get("/health")
            training_response = await training_task
            return training_was_active_at_health_request, health_response, training_response

    training_was_active, health_response, training_response = asyncio.run(send_requests())

    assert training_was_active is True
    assert health_response.status_code == 200
    assert training_response.status_code == 200


def test_api_key_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WETRAIN_API_KEY", "secret-token")
    assert client.get("/health").status_code == 200
    denied = client.post(
        "/experiments",
        json={
            "experiment_name": "auth-denied",
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 2},
        },
    )
    assert denied.status_code == 401
    allowed = client.post(
        "/experiments",
        json={
            "experiment_name": "auth-ok",
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 2},
        },
        headers={"X-API-Key": "secret-token"},
    )
    assert allowed.status_code == 200
    monkeypatch.delenv("WETRAIN_API_KEY", raising=False)


def test_remote_intervene_and_rsi_reset() -> None:
    create_payload = {
        "experiment_name": "remote-ctrl",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
        "interventions": {"type": "learning_rate", "max_calls": 2, "cooldown_steps": 0, "min_lr": 1e-4, "max_lr": 0.5},
    }
    client.post("/experiments", json=create_payload)
    client.post("/experiments/remote-ctrl/steps", json={"step": 1, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1}})

    ok = client.post(
        "/experiments/remote-ctrl/intervene",
        json={"action": "adjust_learning_rate", "reason": "manual decay", "payload": {"learning_rate": 0.02}},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["allowed"] is True
    assert data["applied_value"] == pytest.approx(0.02)

    rejected = client.post(
        "/experiments/remote-ctrl/intervene",
        json={"action": "adjust_learning_rate", "reason": "too low", "payload": {"learning_rate": 1e-7}},
    )
    assert rejected.status_code == 200
    assert rejected.json()["allowed"] is False

    reset_res = client.post("/experiments/remote-ctrl/rsi/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["reset"] is True
    assert reset_res.json()["blocked"] is False


def test_remote_supervisor_reviews_workflow() -> None:
    from wetrain.agents import AgentDecision
    from wetrain.governance import InterventionPolicy
    from wetrain.governance.supervisor import HumanSupervisor
    from wetrain.server.app import _experiments

    create_payload = {
        "experiment_name": "review-exp",
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 10},
    }
    client.post("/experiments", json=create_payload)
    bridge = _experiments["review-exp"]
    policy = InterventionPolicy.learning_rate(max_calls=5, min_lr=1e-4, max_lr=1.0)
    bridge.intervention_policy = policy
    bridge.agent_orchestrator.intervention_policy = policy
    sup = HumanSupervisor(auto_approve=set())
    bridge.supervisor = sup
    bridge.agent_orchestrator.supervisor = sup

    approved, req = sup.review(
        "adaptive-lr-agent",
        AgentDecision(action="adjust_learning_rate", reason="needs human check", payload={"learning_rate": 0.01}),
        step=2,
    )
    assert approved is False
    sup.update_review_context(
        req,
        timeline_id=None,
        observed_step=None,
        contributing_agents=("adaptive-lr-agent", "second-lr-agent"),
    )

    pending = client.get("/experiments/review-exp/reviews")
    assert pending.status_code == 200
    items = pending.json()
    assert len(items) == 1
    assert items[0]["id"] == req.id
    assert items[0]["contributing_agents"] == ["adaptive-lr-agent", "second-lr-agent"]

    resolved = client.post(
        f"/experiments/review-exp/reviews/{req.id}",
        json={"approved": True, "reason": "operator LGTM"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "approved"
    assert resolved.json()["contributing_agents"] == ["adaptive-lr-agent", "second-lr-agent"]
    assert client.get("/experiments/review-exp/reviews").json() == []


def test_merged_lr_contributors_survive_runtime_review_and_rest_approval() -> None:
    from wetrain import (
        AgentDecision,
        HumanSupervisor,
        InterventionPolicy,
        MergeSameActionStrategy,
        RuntimeAgentCoordinator,
    )
    from wetrain.server.app import _experiments

    class LRAgent:
        def __init__(self, name: str, learning_rate: float) -> None:
            self.name = name
            self.learning_rate = learning_rate

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "merged review probe", {"learning_rate": self.learning_rate})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    name = f"merged-review-{len(_experiments)}"
    created = client.post("/experiments", json={
        "experiment_name": name,
        "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 5},
    })
    try:
        assert created.status_code == 200
        bridge = _experiments[name]
        policy = InterventionPolicy.learning_rate(max_calls=5, min_lr=1e-4, max_lr=1.0)
        bridge.intervention_policy = policy
        bridge.agent_orchestrator.intervention_policy = policy
        first = LRAgent("merged-lr-a", 0.02)
        second = LRAgent("merged-lr-b", 0.04)
        bridge.agents = [first, second]
        supervisor = HumanSupervisor(auto_approve=set())
        bridge.supervisor = supervisor
        bridge.agent_coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())

        stepped = client.post(f"/experiments/{name}/steps", json={
            "step": 1,
            "metrics": {"loss": 1.0},
            "optimization": {"learning_rate": 0.1},
        })
        assert stepped.status_code == 200, stepped.text
        pending = client.get(f"/experiments/{name}/reviews").json()
        assert len(pending) == 1
        assert pending[0]["agent_name"] == "merged-lr-a"
        assert pending[0]["contributing_agents"] == ["merged-lr-a", "merged-lr-b"]
        assert pending[0]["payload"] == {"learning_rate": 0.03}

        resolved = client.post(
            f"/experiments/{name}/reviews/{pending[0]['id']}",
            json={"approved": True, "reason": "approve merged control"},
        )
        assert resolved.status_code == 200, resolved.text
        assert resolved.json()["contributing_agents"] == ["merged-lr-a", "merged-lr-b"]
        assert bridge.state.learning_rate == 0.03
        applied_event = next(event for event in bridge.event_log.events if event.kind == "agent_action")
        assert applied_event.payload["contributing_agents"] == ["merged-lr-a", "merged-lr-b"]
    finally:
        if name in _experiments:
            client.delete(f"/experiments/{name}")


def test_rest_review_applies_to_the_exact_duplicate_named_agent_instance() -> None:
    from wetrain.agents import AgentDecision, BaseAgent
    from wetrain.server.agent_config import register_agent_factory, unregister_agent_factory
    from wetrain.server.app import _experiments

    class DuplicateNameAgent(BaseAgent):
        name = "duplicate-review-agent"

        def __init__(self, variant: str) -> None:
            self.variant = variant

        def decide(self, graph, state):
            if self.variant == "decoy":
                return None
            return AgentDecision(
                "adjust_learning_rate",
                "review the second same-named agent's proposal",
                {"learning_rate": 0.03},
            )

        def apply(self, graph, mutations, decision) -> None:
            if self.variant == "decoy":
                raise AssertionError("approval was routed to the wrong same-named Agent")
            mutations.set_learning_rate(decision.payload["learning_rate"])

    agent_type = "tests.duplicate_review_agent"
    register_agent_factory(
        agent_type,
        lambda options, goal: DuplicateNameAgent(options["variant"]),
        fields={"variant"},
    )
    name = f"duplicate-review-instance-{len(_experiments)}"
    try:
        created = client.post("/experiments", json={
            "experiment_name": name,
            "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 3},
            "agents": [
                {"type": agent_type, "variant": "decoy"},
                {"type": agent_type, "variant": "reviewed"},
            ],
            "interventions": {
                "max_calls": 1,
                "cooldown_steps": 0,
                "min_lr": 0.001,
                "max_lr": 0.2,
            },
            "supervisor": {"auto_approve": []},
        })
        assert created.status_code == 200, created.text
        bridge = _experiments[name]
        assert bridge.agents[0].name == bridge.agents[1].name

        stepped = client.post(f"/experiments/{name}/steps", json={
            "step": 1,
            "metrics": {"loss": 1.0},
            "optimization": {"learning_rate": 0.1},
        })
        assert stepped.status_code == 200, stepped.text
        pending = client.get(f"/experiments/{name}/reviews").json()
        assert len(pending) == 1
        actor_ref = pending[0]["agent_ref"]
        assert actor_ref
        assert pending[0]["agent_name"] == "duplicate-review-agent"

        resolved = client.post(
            f"/experiments/{name}/reviews/{pending[0]['id']}",
            json={"approved": True, "reason": "approve exact actor"},
        )

        assert resolved.status_code == 200, resolved.text
        assert resolved.json()["agent_ref"] == actor_ref
        assert bridge.state.learning_rate == 0.03
        action_event = next(event for event in bridge.event_log.events if event.kind == "agent_action")
        assert action_event.payload["agent_name"] == "duplicate-review-agent"
        assert action_event.payload["agent_ref"] == actor_ref
        review_event = next(
            event for event in bridge.event_log.events if event.kind == "remote_review_resolved"
        )
        assert review_event.payload["agent_ref"] == actor_ref
    finally:
        if name in _experiments:
            client.delete(f"/experiments/{name}")
        assert unregister_agent_factory(agent_type)
