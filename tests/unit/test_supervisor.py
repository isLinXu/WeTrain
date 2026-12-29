from __future__ import annotations

import pytest

from wetrain import AgentDecision, AgentProposal, HumanSupervisor


def test_supervisor_canonicalizes_auto_approved_actions():
    supervisor = HumanSupervisor(auto_approve={"set_learning_rate"})

    approved, request = supervisor.review(
        "operator",
        AgentDecision("adjust_learning_rate", "safe LR update", {"learning_rate": 0.01}),
    )

    assert approved
    assert request.status == "approved"
    assert request.expires_at is None
    assert not supervisor.pending_reviews


def test_supervisor_auto_approves_legacy_decision_alias():
    supervisor = HumanSupervisor()

    approved, request = supervisor.review(
        "operator",
        AgentDecision("set_learning_rate", "legacy LR update", {"learning_rate": 0.01}),
    )

    assert approved
    assert request.action == "set_learning_rate"
    assert request.status == "approved"
    assert not supervisor.pending_reviews


def test_supervisor_canonicalizes_proposal_alias_before_review():
    supervisor = HumanSupervisor()
    proposal = AgentProposal(
        "operator", "set_learning_rate", 0.7, "legacy LR proposal", risk="medium"
    )

    approved, approval_required = supervisor.review_proposal(proposal)

    assert approved
    assert not approval_required


def test_high_risk_auto_approved_alias_still_records_review_requirement():
    supervisor = HumanSupervisor()
    proposal = AgentProposal(
        "operator", "set_learning_rate", 0.7, "high-risk legacy LR", risk="high"
    )

    approved, approval_required = supervisor.review_proposal(proposal)

    assert approved
    assert approval_required


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "5"])
def test_supervisor_rejects_invalid_review_timeout(timeout):
    with pytest.raises(ValueError, match="review_timeout_seconds"):
        HumanSupervisor(review_timeout_seconds=timeout)


def test_expired_review_cannot_be_resolved_as_approved(monkeypatch):
    import wetrain.supervisor as supervisor_shim

    assert supervisor_shim.HumanSupervisor is HumanSupervisor
    current_time = [100.0]
    monkeypatch.setattr("wetrain.governance.supervisor.time", lambda: current_time[0])
    supervisor = HumanSupervisor(auto_approve=set(), review_timeout_seconds=5)
    _, request = supervisor.review(
        "operator",
        AgentDecision("adjust_learning_rate", "needs review", {"learning_rate": 0.01}),
        step=3,
    )

    assert request.expires_at == 105.0
    assert supervisor.expire_pending(now=104.99) == []
    resolved = supervisor.resolve(request.id, approved=True, now=105.0)

    assert resolved is request
    assert resolved.status == "expired"
    assert request.id not in supervisor.pending_reviews


def test_legacy_shim_time_patch_remains_compatible(monkeypatch):
    import wetrain.supervisor as supervisor_shim

    current_time = [200.0]
    monkeypatch.setattr(supervisor_shim, "time", lambda: current_time[0])
    supervisor = HumanSupervisor(auto_approve=set(), review_timeout_seconds=5)
    _, request = supervisor.review(
        "operator",
        AgentDecision("adjust_learning_rate", "needs review", {"learning_rate": 0.01}),
    )

    assert request.expires_at == 205.0


def test_review_without_timeout_remains_pending_until_resolved():
    supervisor = HumanSupervisor(auto_approve=set())
    _, request = supervisor.review("operator", AgentDecision("stop_training", "review"))

    assert request.expires_at is None
    assert supervisor.expire_pending(now=10**12) == []
    assert supervisor.resolve(request.id, approved=False).status == "rejected"


def test_same_named_agents_keep_distinct_pending_review_references():
    class Agent:
        name = "shared-display-name"

    first = Agent()
    second = Agent()
    supervisor = HumanSupervisor(auto_approve=set())
    decision = AgentDecision("stop_training", "review")

    _, first_request = supervisor.review_for_agent(first.name, decision, first)
    _, second_request = supervisor.review_for_agent(second.name, decision, second)

    assert first_request.agent_ref != second_request.agent_ref
    assert supervisor.agent_for_review(first_request.id) is first
    assert supervisor.agent_for_review(second_request.id) is second
    with pytest.raises(ValueError, match="cannot be rebound"):
        supervisor.bind_review_agent(first_request, second)
    assert supervisor.agent_for_review(first_request.id) is first
    assert supervisor.resolve(first_request.id, approved=False) is first_request
    assert supervisor.agent_for_review(first_request.id) is None


def test_pending_review_decision_and_payload_are_read_only_snapshots():
    from wetrain.governance.supervisor import review_request_to_dict

    supervisor = HumanSupervisor(auto_approve=set())
    decision = AgentDecision(
        "adjust_learning_rate",
        "review exact proposal",
        {"learning_rate": 0.01, "metadata": {"tags": ["before"]}},
        execution_path=(1, 2),
    )
    _, request = supervisor.review_for_agent("snapshot-agent", decision, object(), step=4)

    decision.payload["learning_rate"] = 0.9
    exposed_payload = request.payload
    exposed_payload["learning_rate"] = 0.8
    exposed_payload["metadata"]["tags"].append("after")

    assert request.payload == {
        "learning_rate": 0.01,
        "metadata": {"tags": ["before"]},
    }
    assert review_request_to_dict(request)["payload"] == request.payload
    with pytest.raises(AttributeError):
        request.action = "stop_training"
    with pytest.raises(AttributeError):
        request.execution_path = ()
    with pytest.raises(AttributeError):
        request.timeline_id = "forged-timeline"
    with pytest.raises(AttributeError):
        request.payload = {"learning_rate": 0.8}
    with pytest.raises(AttributeError):
        request.status = "approved"
    with pytest.raises(TypeError):
        supervisor.pending_reviews[request.id] = request

    assert supervisor.resolve(request.id, approved=True) is request
    assert request.status == "approved"
