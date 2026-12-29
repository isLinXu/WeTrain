"""Delayed composite approval drives real CPU optimizer updates."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AgentDecision,
    EarlyStoppingAgent,
    Experiment,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
    TorchExperiment,
    WarmupLRAgent,
)
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_foreign_chain_keeps_native_training_when_stop_budget_is_zero(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    agent = ChainedAgent([
        WarmupLRAgent(warmup_steps=1, target_lr=0.05),
        EarlyStoppingAgent(metric="plateau_probe", patience=1, reset_on_lr_decay=False),
    ])
    policy = InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.2)
    policy.rules["stop_training"] = InterventionRule(max_calls=0)
    adapter = (Experiment("foreign-chain").artifacts(tmp_path).optimizer("sgd", learning_rate=0.1)
               .goal(max_steps=4).agent(agent).interventions(policy).foreign_adapter(optimizer=optimizer))
    for step in (1, 2, 3):
        optimizer.zero_grad()
        loss = model(torch.ones(1, 1)).square().mean()
        loss.backward()
        optimizer.step()
        result = adapter.report_step({"loss": loss.item(), "plateau_probe": 1.0}, step=step)
        assert not result.should_stop
    # First native update at .1, then two updates at the governed .05.
    assert model.weight.item() == pytest.approx(0.8 * 0.9 * 0.9)
    assert optimizer.param_groups[0]["lr"] == 0.05
    assert adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    adapter.finish()


def test_delayed_approval_preserves_native_update_and_group_ratios(tmp_path):
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(1.0)
    optimizer = torch.optim.SGD([
        {"params": [model.weight], "lr": 0.1},
        {"params": [model.bias], "lr": 0.2},
    ])
    x, y = torch.ones(1, 1), torch.zeros(1, 1)
    agent = CompositeAgent([WarmupLRAgent(warmup_steps=1, target_lr=0.05), EarlyStoppingAgent(patience=1)])
    exp = (TorchExperiment("review-native").artifacts(tmp_path)
           .torch(model=model, optimizer=optimizer, dataloader=DataLoader(TensorDataset(x, y)), loss_fn=nn.MSELoss())
           .goal(max_steps=10)
           .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.2))
           .agent(agent))
    bridge = exp.bridge(backend=exp.torch_adapter)
    bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    for step in (1, 2):
        bridge.observe_step({"loss": 1.0}, step=step, optimization={"learning_rate": 0.1})
    request = next(item for item in supervisor.pending_reviews.values() if item.action == "adjust_learning_rate")
    command = AgentDecision(request.action, request.reason, request.payload, request.execution_path)
    assert bridge.active_agent_orchestrator().apply_agent_decision(
        agent, command, bridge.agent_services(), approved_by_human=True,
    )
    supervisor.resolve(request.id, approved=True)
    assert bridge.state.status == "running"
    assert [group["lr"] for group in optimizer.param_groups] == [0.05, 0.1]
    optimizer.zero_grad()
    nn.MSELoss()(model(x), y).backward()
    optimizer.step()
    # At weight=bias=1, both gradients are 4; approved LR scales each group.
    assert model.weight.item() == pytest.approx(0.8)
    assert model.bias.item() == pytest.approx(0.6)
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    bridge.finish()
