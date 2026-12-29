"""WeTrain Deep Validation — Multi-dataset, Multi-agent, LLM-advisor integration.

Validates:
  1. MNIST MLP classification (TorchExperiment + AdaptiveLR + GradientHealth + EarlyStopping)
  2. Synthetic regression (TorchExperiment + LLMAdvisorAgent via DeepSeek-v3.2)
  3. GenericTrainingBridge external-loop integration
  4. FashionMNIST CNN classification (deeper model, more agents)
  5. Agent coordination / governance / rollback / memory verification

Usage:
    PYTHONPATH=src .venv/bin/python examples/wetrain_deep_validation.py
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from wetrain import (
    AdaptiveLRAgent,
    Callback,
    EarlyStoppingAgent,
    Experiment,
    GenericTrainingBridge,
    GradientHealthAgent,
    Goal,
    Graph,
    LLMAdvisorAgent,
    LLMConfig,
    MemoryAgent,
    OpenAICompatibleLLMClient,
    PlateauLRDecayAgent,
    ReportAgent,
    TorchExperiment,
    WarmupLRAgent,
)
from wetrain.core.callback import CallbackContext
from wetrain.core.graph import GraphNode, GraphEdge

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("WETRAIN_LKEAP_API_KEY")
API_URL = "https://api.lkeap.cloud.tencent.com/v1"
API_MODEL = "deepseek-v3.2"

RESULTS: dict[str, dict] = {}


def _build_llm_client():
    if not API_KEY:
        raise RuntimeError("Set WETRAIN_LKEAP_API_KEY for the Tencent LKEAP endpoint")
    return OpenAICompatibleLLMClient(
        LLMConfig.cloud(
            model=API_MODEL,
            base_url=API_URL,
            explicit_api_key=API_KEY,
            timeout_seconds=60.0,
            max_tokens=1024,  # deepseek-v3.2 is a reasoning model — needs budget for chain-of-thought
        )
    )


def evaluate(model, loader):
    model.eval()
    dev = next(model.parameters()).device
    correct = total = 0
    loss_sum = 0.0
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss_sum += loss_fn(out, y).item() * x.size(0)
            _, pred = torch.max(out, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    return 100.0 * correct / total, loss_sum / total


# ---------------------------------------------------------------------------
# Test 1: MNIST MLP — full epoch with agent supervision
# ---------------------------------------------------------------------------

def test_1_mnist_mlp():
    print("\n" + "=" * 70)
    print("TEST 1: MNIST MLP Classification (TorchExperiment + 5 Agents)")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    BATCH_SIZE = 128
    STEPS_PER_EPOCH = 469  # 60000/128

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    class EpochEval(Callback):
        def __init__(self, test_loader, model):
            self.test_loader = test_loader
            self.model = model
            self.accs = []

        def on_epoch_end(self, ctx: CallbackContext) -> None:
            acc, loss = evaluate(self.model, self.test_loader)
            self.accs.append(acc)
            print(f"    [Epoch {ctx.state.epoch}] test_acc={acc:.2f}%  test_loss={loss:.4f}")

    epoch_cb = EpochEval(test_loader, model)

    print(f"  Device: {device}")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Steps: {STEPS_PER_EPOCH * 2} (2 epochs)")

    t0 = time.monotonic()
    result = (
        TorchExperiment("validate-mnist-mlp")
        .torch(model=model, optimizer=optimizer, dataloader=train_loader, loss_fn=loss_fn, device="mps")
        .goal(
            primary_metric="loss",
            direction="min",
            target=0.01,
            max_steps=STEPS_PER_EPOCH * 2,
            steps_per_epoch=STEPS_PER_EPOCH,
        )
        .agent(WarmupLRAgent(warmup_steps=50))
        .agent(AdaptiveLRAgent(patience=5, reduce_factor=0.5, min_lr=1e-6))
        .agent(GradientHealthAgent(max_gradient_norm=10.0))
        .agent(EarlyStoppingAgent(metric="loss", patience=STEPS_PER_EPOCH))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .callbacks(epoch_cb)
        .run()
    )
    elapsed = time.monotonic() - t0

    acc, loss = evaluate(model, test_loader)

    info = {
        "status": result.state.status,
        "steps": result.state.step,
        "time_s": round(elapsed, 1),
        "best_loss": round(result.state.best_metric, 6),
        "final_loss": round(result.state.metric("loss"), 6),
        "test_acc": round(acc, 2),
        "test_loss": round(loss, 4),
        "epoch_accs": [round(a, 2) for a in epoch_cb.accs],
        "events": len(result.events.events),
        "lr_changes": _count_lr_events(result),
    }
    print(f"  RESULT: {json.dumps(info, indent=2)}")
    RESULTS["test1_mnist_mlp"] = info
    return info


# ---------------------------------------------------------------------------
# Test 2: Synthetic regression with LLM advisor (DeepSeek-v3.2)
# ---------------------------------------------------------------------------

def test_2_regression_llm():
    print("\n" + "=" * 70)
    print("TEST 2: Synthetic Regression + DeepSeek-v3.2 LLM Advisor")
    print("=" * 70)

    torch.manual_seed(42)
    # y = 3x + 2 + noise, 512 samples
    x = torch.linspace(0, 2, 512).reshape(-1, 1)
    y = 3.0 * x + 2.0 + torch.randn_like(x) * 0.1

    model = nn.Linear(1, 1)
    with torch.no_grad():
        nn.init.constant_(model.weight, 0.5)
        nn.init.constant_(model.bias, 0.5)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    dataloader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    loss_fn = nn.MSELoss()

    client = _build_llm_client()
    llm_agent = LLMAdvisorAgent(
        client=client,
        trigger_every_steps=5,
        min_lr=1e-5,
        max_lr=0.5,
        max_retries=2,
        retry_base_delay=1.0,
        token_budget=10000,
        min_call_interval=1.0,
    )

    print(f"  LLM: {API_MODEL} @ {API_URL}")
    print(f"  Init: w={model.weight.item():.4f}, b={model.bias.item():.4f}")
    print(f"  Target: w≈3.0, b≈2.0")
    print(f"  Token budget: {llm_agent.token_budget}")

    t0 = time.monotonic()
    result = (
        TorchExperiment("validate-regression-llm")
        .torch(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=loss_fn)
        .goal(primary_metric="loss", direction="min", target=0.005, max_steps=80)
        .agent(AdaptiveLRAgent(patience=8, reduce_factor=0.7, min_lr=1e-6))
        .agent(GradientHealthAgent(max_gradient_norm=50.0))
        .agent(llm_agent)
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .run()
    )
    elapsed = time.monotonic() - t0

    info = {
        "status": result.state.status,
        "steps": result.state.step,
        "time_s": round(elapsed, 1),
        "final_loss": round(result.state.metric("loss"), 6),
        "best_loss": round(result.state.best_metric, 6),
        "weight": round(model.weight.item(), 4),
        "bias": round(model.bias.item(), 4),
        "tokens_used": llm_agent.tokens_used,
        "tokens_remaining": llm_agent.tokens_remaining,
        "llm_last_step": llm_agent._last_decision_step,
        "llm_error": str(llm_agent._last_error) if llm_agent._last_error else None,
        "final_lr": result.graph.get("optimizer").config["learning_rate"],
        "events": len(result.events.events),
    }
    print(f"  RESULT: {json.dumps(info, indent=2)}")
    RESULTS["test2_regression_llm"] = info
    return info


# ---------------------------------------------------------------------------
# Test 3: GenericTrainingBridge — external loop integration
# ---------------------------------------------------------------------------

def test_3_generic_bridge():
    print("\n" + "=" * 70)
    print("TEST 3: GenericTrainingBridge (External Loop + Agent Supervision)")
    print("=" * 70)

    # Synthetic quadratic: y = x^2, 256 samples
    torch.manual_seed(0)
    x = torch.linspace(-2, 2, 256).reshape(-1, 1)
    y = x ** 2 + torch.randn_like(x) * 0.05

    model = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    dataloader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)

    # Build graph and goal for the bridge
    graph = Graph()
    graph.add_node(GraphNode("model", "model", {"architecture": "MLP(1->32->1)"}))
    graph.add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.01}))
    graph.add_node(GraphNode("loss_fn", "loss", {"type": "mse"}))
    graph.add_edge(GraphEdge("model", "optimizer", "feeds"))
    graph.add_edge(GraphEdge("optimizer", "loss_fn", "feeds"))

    goal = Goal(primary_metric="loss", direction="min", target=0.01, max_steps=50)

    bridge = GenericTrainingBridge(
        experiment_name="validate-bridge",
        graph=graph,
        goal=goal,
        agents=[
            AdaptiveLRAgent(patience=5, reduce_factor=0.5, min_lr=1e-6),
            GradientHealthAgent(max_gradient_norm=20.0),
            MemoryAgent(),
            ReportAgent(),
        ],
    )

    print(f"  Model: MLP(1->32->1), params={sum(p.numel() for p in model.parameters())}")
    print(f"  Data: 256 samples, y=x^2+noise")

    t0 = time.monotonic()
    data_iter = iter(dataloader)
    losses = []
    for step in range(1, 51):
        try:
            bx, by = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            bx, by = next(data_iter)

        optimizer.zero_grad()
        pred = model(bx)
        loss = loss_fn(pred, by)
        loss.backward()
        optimizer.step()

        step_result = bridge.observe_step(
            metrics={"loss": loss.item(), "gradient_norm": _grad_norm(model)},
            optimization={"learning_rate": optimizer.param_groups[0]["lr"]},
            step=step,
        )
        losses.append(loss.item())
        if step % 10 == 0:
            print(f"    step={step:3d}  loss={loss.item():.4f}  lr={optimizer.param_groups[0]['lr']:.5f}")
        if step_result.should_stop:
            print(f"    bridge signaled stop at step {step}")
            break

    elapsed = time.monotonic() - t0
    finish_result = bridge.finish()

    info = {
        "steps": len(losses),
        "time_s": round(elapsed, 1),
        "final_loss": round(losses[-1], 6),
        "best_loss": round(min(losses), 6),
        "loss_curve": [round(l, 4) for l in losses[::5]],
        "events": len(bridge.event_log.events),
        "status": bridge.state.status,
    }
    print(f"  RESULT: {json.dumps(info, indent=2)}")
    RESULTS["test3_generic_bridge"] = info
    return info


# ---------------------------------------------------------------------------
# Test 4: FashionMNIST CNN — deeper model, multiple agents
# ---------------------------------------------------------------------------

def test_4_fashionmnist_cnn():
    print("\n" + "=" * 70)
    print("TEST 4: FashionMNIST CNN (Deeper Model + Multi-Agent)")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    BATCH_SIZE = 128
    STEPS = 400  # ~0.85 epoch

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(32 * 7 * 7, 64)
            self.fc2 = nn.Linear(64, 10)

        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = torch.relu(self.fc1(x))
            return self.fc2(x)

    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    print(f"  Device: {device}")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Steps: {STEPS}")

    t0 = time.monotonic()
    result = (
        TorchExperiment("validate-fashion-cnn")
        .torch(model=model, optimizer=optimizer, dataloader=train_loader, loss_fn=loss_fn, device="mps")
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=STEPS)
        .agent(WarmupLRAgent(warmup_steps=20))
        .agent(AdaptiveLRAgent(patience=10, reduce_factor=0.5, min_lr=1e-6))
        .agent(GradientHealthAgent(max_gradient_norm=5.0))
        .agent(EarlyStoppingAgent(metric="loss", patience=50))
        .agent(PlateauLRDecayAgent(metric="loss", patience=8, factor=0.5))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .run()
    )
    elapsed = time.monotonic() - t0

    acc, loss = evaluate(model, test_loader)

    info = {
        "status": result.state.status,
        "steps": result.state.step,
        "time_s": round(elapsed, 1),
        "best_loss": round(result.state.best_metric, 6),
        "final_loss": round(result.state.metric("loss"), 6),
        "test_acc": round(acc, 2),
        "test_loss": round(loss, 4),
        "events": len(result.events.events),
        "lr_changes": _count_lr_events(result),
    }
    print(f"  RESULT: {json.dumps(info, indent=2)}")
    RESULTS["test4_fashion_cnn"] = info
    return info


# ---------------------------------------------------------------------------
# Test 5: LLM advisor on MNIST (LLM-driven LR adaptation)
# ---------------------------------------------------------------------------

def test_5_mnist_llm_advisor():
    print("\n" + "=" * 70)
    print("TEST 5: MNIST + DeepSeek-v3.2 LLM Advisor (LLM-driven LR)")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    BATCH_SIZE = 128
    STEPS = 150

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    client = _build_llm_client()
    llm_agent = LLMAdvisorAgent(
        client=client,
        trigger_every_steps=15,
        min_lr=1e-5,
        max_lr=0.3,
        max_retries=2,
        retry_base_delay=1.0,
        token_budget=8000,
        min_call_interval=2.0,
    )

    print(f"  LLM: {API_MODEL}")
    print(f"  Steps: {STEPS}, trigger every 15 steps")
    print(f"  Token budget: {llm_agent.token_budget}")

    t0 = time.monotonic()
    result = (
        TorchExperiment("validate-mnist-llm")
        .torch(model=model, optimizer=optimizer, dataloader=train_loader, loss_fn=loss_fn, device="mps")
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=STEPS)
        .agent(GradientHealthAgent(max_gradient_norm=50.0))
        .agent(llm_agent)
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .run()
    )
    elapsed = time.monotonic() - t0

    acc, loss = evaluate(model, test_loader)

    info = {
        "status": result.state.status,
        "steps": result.state.step,
        "time_s": round(elapsed, 1),
        "best_loss": round(result.state.best_metric, 6),
        "final_loss": round(result.state.metric("loss"), 6),
        "test_acc": round(acc, 2),
        "test_loss": round(loss, 4),
        "tokens_used": llm_agent.tokens_used,
        "llm_last_step": llm_agent._last_decision_step,
        "llm_error": str(llm_agent._last_error) if llm_agent._last_error else None,
        "final_lr": result.graph.get("optimizer").config["learning_rate"],
        "events": len(result.events.events),
    }
    print(f"  RESULT: {json.dumps(info, indent=2)}")
    RESULTS["test5_mnist_llm"] = info
    return info


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return math.sqrt(total)


def _count_lr_events(result):
    count = 0
    if result.events:
        for evt in result.events.events:
            if hasattr(evt, "type") and "learning_rate" in str(getattr(evt, "type", "")):
                count += 1
            elif hasattr(evt, "data") and "adjust_learning_rate" in str(evt.data):
                count += 1
    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not API_KEY:
        raise SystemExit("Set WETRAIN_LKEAP_API_KEY for the Tencent LKEAP endpoint")
    print("=" * 70)
    print("WeTrain Deep Validation Suite")
    print(f"PyTorch: {torch.__version__}  Device: {'mps' if torch.backends.mps.is_available() else 'cpu'}")
    print(f"LLM: {API_MODEL} @ {API_URL}")
    print("=" * 70)

    tests = [
        ("test1", test_1_mnist_mlp),
        ("test2", test_2_regression_llm),
        ("test3", test_3_generic_bridge),
        ("test4", test_4_fashionmnist_cnn),
        ("test5", test_5_mnist_llm_advisor),
    ]

    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            RESULTS[name] = {"error": str(exc)}

    # Summary
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    for name, info in RESULTS.items():
        if "error" in info:
            print(f"  {name}: FAILED - {info['error']}")
        else:
            status = info.get("status", "ok")
            print(f"  {name}: {status} - {json.dumps(info)}")

    # Save results
    out_path = "./output/wetrain_validation_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    failures = sum(1 for v in RESULTS.values() if "error" in v)
    print(f"\n  {len(RESULTS) - failures}/{len(RESULTS)} tests passed")
    return failures == 0


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
