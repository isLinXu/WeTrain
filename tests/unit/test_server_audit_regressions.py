"""Remote controls share the normal governance and rollback execution path."""
import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from wetrain import (
    AgentDecision,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
)
from wetrain.server import app
from wetrain.server.app import _experiments

pytestmark = pytest.mark.server


@pytest.mark.parametrize("restore", [False, True])
def test_pending_review_cannot_reauthorize_a_discarded_timeline(remote, restore):
    from wetrain import BaseAgent

    class LR(BaseAgent):
        name = "review-timeline-lr"

        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "observed loss", {"learning_rate": 0.05})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    client, bridge, url = remote(f"review-timeline-{restore}")
    bridge.agents = [LR()]
    bridge.supervisor = HumanSupervisor(auto_approve=set())
    bridge.intervention_policy = InterventionPolicy.learning_rate(max_calls=5)
    assert client.post(f"{url}/steps", json={
        "step": 1, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1},
    }).status_code == 200
    pending = client.get(f"{url}/reviews").json()[0]
    assert pending["timeline_id"] == bridge.state.timeline_id
    assert pending["observed_step"] == 1
    if restore:
        assert bridge.restore_from_payload({"state": bridge.state.to_dict()})
    response = client.post(f"{url}/reviews/{pending['id']}", json={"approved": True})
    assert response.status_code == (409 if restore else 200)
    assert bridge.state.learning_rate == (0.1 if restore else 0.05)
    if restore:
        assert not bridge.intervention_tracker.counts
        # A new proposal on the restored timeline remains approvable.
        assert client.post(f"{url}/steps", json={"step": 2, "metrics": {"loss": 1.0}}).status_code == 200
        fresh = client.get(f"{url}/reviews").json()[-1]
        assert fresh["timeline_id"] == bridge.state.timeline_id != pending["timeline_id"]
        assert client.post(f"{url}/reviews/{fresh['id']}", json={"approved": True}).status_code == 200
        assert bridge.state.learning_rate == 0.05


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stop_budget", [0, 1])
def test_chained_reviews_apply_only_approved_child(remote, nested, stop_budget):
    from wetrain import EarlyStoppingAgent, InterventionPolicy, InterventionRule, WarmupLRAgent
    from wetrain.orchestration.composite import ChainedAgent, CompositeAgent

    client, bridge, url = remote(f"chain-review-{nested}-{stop_budget}")
    agent = ChainedAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.05), EarlyStoppingAgent(patience=1)])
    if nested:
        agent = CompositeAgent([agent])
    bridge.agents = [agent]
    bridge.supervisor = HumanSupervisor(auto_approve=set())
    bridge.intervention_policy = InterventionPolicy(rules={
        "adjust_learning_rate": InterventionRule(max_calls=5),
        "stop_training": InterventionRule(max_calls=stop_budget),
    })
    for step in (1, 2):
        response = client.post(f"{url}/steps", json={
            "step": step, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1},
        })
        assert response.status_code == 200
    pending = client.get(f"{url}/reviews").json()
    assert {item["action"] for item in pending} == {"adjust_learning_rate", "stop_training"}
    lr = next(item for item in pending if item["action"] == "adjust_learning_rate")
    stop = next(item for item in pending if item["action"] == "stop_training")
    assert lr["execution_path"] == ([0, 0] if nested else [0])
    assert client.post(f"{url}/reviews/{lr['id']}", json={"approved": True}).status_code == 200
    assert bridge.state.status == "running"
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    response = client.post(f"{url}/reviews/{stop['id']}", json={"approved": True})
    assert response.status_code == (200 if stop_budget else 409)
    assert bridge.state.status == ("max_steps_reached" if stop_budget else "running")
    assert bridge.intervention_tracker.counts.get("stop_training", 0) == stop_budget


@pytest.mark.parametrize("nested", [False, True])
def test_delayed_composite_review_keeps_lr_executor(remote, nested):
    from wetrain import EarlyStoppingAgent, InterventionPolicy, InterventionRule, WarmupLRAgent
    from wetrain.orchestration.composite import CompositeAgent

    client, bridge, url = remote(f"composite-route-{nested}")
    comp = CompositeAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.05), EarlyStoppingAgent(patience=1)])
    if nested:
        comp = CompositeAgent([comp])
    bridge.agents = [comp]
    bridge.supervisor = HumanSupervisor(auto_approve=set())
    bridge.intervention_policy = InterventionPolicy(rules={
        "adjust_learning_rate": InterventionRule(max_calls=5),
        "stop_training": InterventionRule(max_calls=0),
    })
    for step in (1, 2):
        response = client.post(f"{url}/steps", json={
            "step": step, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1},
        })
        assert response.status_code == 200
    pending = client.get(f"{url}/reviews").json()
    old = next(item for item in pending if item["action"] == "adjust_learning_rate")
    assert old["execution_path"] == ([0, 0] if nested else [0])
    response = client.post(f"{url}/reviews/{old['id']}", json={"approved": True})
    assert response.status_code == 200, response.text
    assert bridge.state.status == "running"
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    stop = next(item for item in pending if item["action"] == "stop_training")
    assert client.post(f"{url}/reviews/{stop['id']}", json={"approved": True}).status_code == 409
    assert bridge.state.status == "running"


def test_removed_composite_cannot_fall_back_to_remote_executor(remote):
    client, bridge, url = remote("composite-removed")
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    _, request = supervisor.review("missing-composite", AgentDecision(
        "adjust_learning_rate", "pending", {"learning_rate": 0.05}, execution_path=(0,),
    ))
    before = bridge.state.learning_rate
    response = client.post(f"{url}/reviews/{request.id}", json={"approved": True})
    assert response.status_code == 409
    assert bridge.state.learning_rate == before
    assert not bridge.intervention_tracker.counts


def test_legacy_review_with_duplicate_agent_names_fails_closed(remote):
    from wetrain import BaseAgent

    class SameNameAgent(BaseAgent):
        name = "legacy-duplicate-review-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    client, bridge, url = remote("legacy-duplicate-review")
    bridge.agents = [SameNameAgent(), SameNameAgent()]
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    _, request = supervisor.review(
        "legacy-duplicate-review-agent",
        AgentDecision("adjust_learning_rate", "ambiguous legacy actor", {"learning_rate": 0.05}),
    )

    response = client.post(f"{url}/reviews/{request.id}", json={"approved": True})

    assert response.status_code == 409
    assert "ambiguous" in response.json()["detail"]
    assert request.id in supervisor.pending_reviews
    assert bridge.state.learning_rate != 0.05
    assert not bridge.intervention_tracker.counts


def test_review_reference_cannot_fall_back_after_agent_replacement(remote):
    from wetrain import BaseAgent

    class SameNameAgent(BaseAgent):
        name = "replaced-review-agent"

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    client, bridge, url = remote("review-agent-replaced")
    reviewed = SameNameAgent()
    bridge.agents = [reviewed]
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    _, request = supervisor.review_for_agent(
        reviewed.name,
        AgentDecision("adjust_learning_rate", "review exact actor", {"learning_rate": 0.05}),
        reviewed,
    )
    bridge.agents = [SameNameAgent()]

    response = client.post(f"{url}/reviews/{request.id}", json={"approved": True})

    assert response.status_code == 409
    assert request.id in supervisor.pending_reviews
    assert bridge.state.learning_rate != 0.05


@pytest.fixture
def remote():
    client = TestClient(app)
    names = []
    def create(name, **kwargs):
        names.append(name)
        response = client.post("/experiments", json={
            "experiment_name": name, "goal": {"primary_metric": "loss", "max_steps": 100}, **kwargs,
        })
        assert response.status_code == 200, response.text
        return client, _experiments[name], f"/experiments/{name}"
    yield create
    for name in names:
        client.delete(f"/experiments/{name}")
    client.close()


@pytest.mark.parametrize("action", ["set_learning_rate", "adjust_learning_rate"])
def test_remote_alias_cannot_bypass_budget(remote, action):
    client, bridge, url = remote(f"audit-alias-{action}", interventions={"max_calls": 0, "max_lr": 0.1})
    before = bridge.state.learning_rate
    response = client.post(f"{url}/intervene", json={"action": action, "payload": {"learning_rate": 10.0}})
    assert response.status_code == 200
    assert not response.json()["allowed"]
    assert bridge.state.learning_rate == before
    assert not bridge.intervention_tracker.counts


def test_review_checks_current_policy_and_does_not_whitelist_future_actions(remote):
    client, bridge, url = remote("audit-review-blocked", interventions={"max_calls": 0, "max_lr": 0.1})
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    _, request = supervisor.review("operator", AgentDecision("adjust_learning_rate", "test", {"learning_rate": 10.0}))
    response = client.post(f"{url}/reviews/{request.id}", json={"approved": True})
    assert response.status_code == 409
    assert bridge.state.learning_rate != 10.0
    assert request.id in supervisor.pending_reviews
    assert not supervisor.auto_approve


def test_approved_review_is_counted_and_watched_once(remote):
    client, bridge, url = remote("audit-review-once", interventions={"max_calls": 1, "max_lr": 0.1}, rollback={"window_steps": 1})
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    client.post(f"{url}/steps", json={"step": 1, "metrics": {"loss": 1.0}, "optimization": {"learning_rate": 0.1}})
    _, request = supervisor.review("operator", AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.05}))
    response = client.post(f"{url}/reviews/{request.id}", json={"approved": True})
    assert response.status_code == 200, response.text
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert len(bridge.rollback_guard.pending) == 1
    assert not supervisor.auto_approve
    assert client.post(f"{url}/reviews/{request.id}", json={"approved": True}).status_code == 404


def test_experiment_api_configures_human_review_for_agent_actions(remote):
    client, bridge, url = remote(
        "review-configured-at-create",
        agents=[{"type": "WarmupLRAgent", "warmup_steps": 2}],
        interventions={"max_calls": 2, "cooldown_steps": 0, "min_lr": 0.001, "max_lr": 0.2},
        supervisor={"auto_approve": []},
    )

    step = client.post(f"{url}/steps", json={
        "step": 1,
        "metrics": {"loss": 1.0},
        "optimization": {"learning_rate": 0.1},
    })
    assert step.status_code == 200, step.text
    assert bridge.supervisor is bridge.agent_orchestrator.supervisor
    pending = client.get(f"{url}/reviews").json()
    assert len(pending) == 1
    assert pending[0]["action"] == "adjust_learning_rate"
    assert pending[0]["expires_at"] is None
    assert bridge.state.learning_rate == pytest.approx(0.1)

    approved = client.post(f"{url}/reviews/{pending[0]['id']}", json={"approved": True})
    assert approved.status_code == 200, approved.text
    assert approved.json()["status"] == "approved"
    assert bridge.state.learning_rate == pytest.approx(0.075)
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_expired_review_is_removed_and_cannot_write_native_control(remote, monkeypatch):
    client, bridge, url = remote(
        "review-expiration",
        agents=[{"type": "WarmupLRAgent", "warmup_steps": 2}],
        interventions={"max_calls": 2, "cooldown_steps": 0, "min_lr": 0.001, "max_lr": 0.2},
        supervisor={"auto_approve": [], "review_timeout_seconds": 30},
    )
    step = client.post(f"{url}/steps", json={
        "step": 1,
        "metrics": {"loss": 1.0},
        "optimization": {"learning_rate": 0.1},
    })
    assert step.status_code == 200, step.text
    pending = client.get(f"{url}/reviews").json()[0]
    assert pending["expires_at"] is not None
    server_module = importlib.import_module("wetrain.server.app")
    monkeypatch.setattr(server_module, "time", lambda: pending["expires_at"] + 1)
    assert client.get(f"{url}/reviews").json() == []

    response = client.post(f"{url}/reviews/{pending['id']}", json={"approved": True})

    assert response.status_code == 410
    assert bridge.state.learning_rate == pytest.approx(0.1)
    assert not bridge.intervention_tracker.counts
    assert pending["id"] not in bridge.supervisor.pending_reviews
    assert any(event.kind == "review_expired" for event in bridge.event_log.events)


def test_experiment_api_rejects_nonpositive_review_timeout():
    client = TestClient(app)
    try:
        response = client.post("/experiments", json={
            "experiment_name": "invalid-review-timeout",
            "goal": {"primary_metric": "loss", "max_steps": 2},
            "supervisor": {"review_timeout_seconds": 0},
        })
    finally:
        client.close()

    assert response.status_code == 422
    assert "review_timeout_seconds" not in _experiments


def test_remote_stop_survives_next_observation(remote):
    client, bridge, url = remote("audit-stop-latch")
    response = client.post(f"{url}/intervene", json={"action": "stop_training"})
    assert response.json()["allowed"]
    response = client.post(f"{url}/steps", json={"step": 1, "metrics": {"loss": 1.0}})
    assert response.json()["should_stop"]
    assert bridge.state.status == "stopped_by_operator"


def test_remote_history_configuration_is_effective(remote):
    client, bridge, url = remote("audit-history-limit", state_history={"max_points": 2})
    for step in range(1, 6):
        response = client.post(f"{url}/steps", json={"step": step, "metrics": {"loss": 1.0 / step}})
        assert response.status_code == 200
    assert bridge.state.history_config.max_points == 2
    assert all(len(series) <= 2 for series in bridge.state.history.values())


@pytest.mark.parametrize('can_recover', [False, True])
def test_operator_stop_survives_error_report_and_next_step(remote, can_recover):
    client, bridge, url = remote(f'stop-error-{can_recover}')
    assert client.post(f'{url}/intervene', json={'action': 'stop_training'}).json()['allowed']
    assert client.post(f'{url}/steps', json={'step': 1, 'metrics': {'loss': 1.0}}).json()['should_stop']
    response = client.post(f'{url}/errors', json={'exception': 'late failure', 'can_recover': can_recover})
    assert response.status_code == 200, response.text
    assert not response.json()['recovered']
    assert bridge.state.status == 'stopped_by_operator'
    response = client.post(f'{url}/steps', json={'step': 2, 'metrics': {'loss': 1.0}})
    assert response.status_code == 200
    assert response.json()['should_stop']
