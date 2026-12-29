"""MNIST Training A/B Comparison: Pure PyTorch vs WeTrain Agent-Native.

Controls:
- Same model (2-layer MLP: 784 -> 128 -> 10)
- Same data (MNIST, batch_size=64, fixed seed=42)
- Same optimizer (SGD, lr=0.1, momentum=0.9)
- Same loss (CrossEntropyLoss)
- Same device (MPS)
- Same number of steps (300 = ~1/3 epoch)

Runs:
  A. Pure PyTorch baseline (no WeTrain at all)
  B. WeTrain with Agents (AdaptiveLR + GradientHealth + EarlyStopping)

Outputs: side-by-side comparison of convergence speed, accuracy, time, overhead.

Usage:
    PYTHONPATH=src .venv/bin/python examples/mnist_ab_comparison.py
"""

from __future__ import annotations

import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from wetrain import (
    AdaptiveLRAgent,
    EarlyStoppingAgent,
    GradientHealthAgent,
    MemoryAgent,
    ReportAgent,
    TorchExperiment,
)


# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------

BATCH_SIZE = 64
STEPS = 300
SEED = 42


def build_model(device):
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).to(device)
    return model


def build_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, test_loader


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
# Run A: Pure PyTorch baseline
# ---------------------------------------------------------------------------

def run_a_pure_pytorch(train_loader, test_loader, device):
    print("\n" + "=" * 60)
    print("RUN A: Pure PyTorch Baseline")
    print("=" * 60)

    model = build_model(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    t0 = time.monotonic()
    data_iter = iter(train_loader)

    for step in range(1, STEPS + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % 50 == 0:
            print(f"  step={step:4d}  loss={loss.item():.4f}")

    elapsed = time.monotonic() - t0

    test_acc, test_loss = evaluate(model, test_loader)

    print(f"  DONE: time={elapsed:.1f}s  steps={STEPS}  train_loss={losses[-1]:.4f}")
    print(f"  test_acc={test_acc:.2f}%  test_loss={test_loss:.4f}")

    return {
        "name": "Pure PyTorch",
        "losses": losses,
        "time": elapsed,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "final_lr": 0.1,
    }


# ---------------------------------------------------------------------------
# Run B: WeTrain with Agents
# ---------------------------------------------------------------------------

def run_b_wetrain_agents(train_loader, test_loader, device):
    print("\n" + "=" * 60)
    print("RUN B: WeTrain + Agents (AdaptiveLR + GradientHealth + EarlyStopping)")
    print("=" * 60)

    model = build_model(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.monotonic()
    result = (
        TorchExperiment("mnist-ab-wetrain")
        .torch(model=model, optimizer=optimizer, dataloader=train_loader, loss_fn=loss_fn)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=STEPS)
        .agent(AdaptiveLRAgent())
        .agent(GradientHealthAgent(max_gradient_norm=50.0))
        .agent(EarlyStoppingAgent(metric="loss", patience=100))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .run()
    )
    elapsed = time.monotonic() - t0

    # Extract per-step loss from state history
    losses = []
    if result.state.history and "loss" in result.state.history:
        for point in result.state.history["loss"]:
            losses.append(point[1])
    else:
        # Fallback: use final metrics
        losses = [result.state.metric("loss")]

    test_acc, test_loss = evaluate(model, test_loader)

    final_lr = result.graph.get("optimizer").config["learning_rate"]
    print(f"  DONE: time={elapsed:.1f}s  steps={result.state.step}  status={result.state.status}")
    print(f"  train_loss={result.state.metric('loss'):.4f}  best_loss={result.state.best_metric:.4f}")
    print(f"  test_acc={test_acc:.2f}%  test_loss={test_loss:.4f}")
    print(f"  final_lr={final_lr}")

    return {
        "name": "WeTrain + Agents",
        "losses": losses,
        "time": elapsed,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "final_lr": final_lr,
        "status": result.state.status,
        "best_loss": result.state.best_metric,
        "events": len(result.events.events) if result.events else 0,
    }


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(a, b):
    print("\n" + "=" * 60)
    print("A/B COMPARISON")
    print("=" * 60)

    print(f"\n{'Metric':<25} {'A: Pure PyTorch':>18} {'B: WeTrain':>18} {'Delta':>12}")
    print("-" * 75)

    # Time
    delta_time = b["time"] - a["time"]
    pct_time = (delta_time / a["time"] * 100) if a["time"] > 0 else 0
    print(f"{'Training time (s)':<25} {a['time']:>18.1f} {b['time']:>18.1f} {pct_time:>+11.1f}%")

    # Steps (same, but show for completeness)
    print(f"{'Steps':<25} {STEPS:>18d} {STEPS:>18d} {'—':>12}")

    # Final train loss
    a_loss = a["losses"][-1] if a["losses"] else float("inf")
    b_loss = b["losses"][-1] if b["losses"] else float("inf")
    delta_loss = b_loss - a_loss
    print(f"{'Final train loss':<25} {a_loss:>18.4f} {b_loss:>18.4f} {delta_loss:>+11.4f}")

    # Best train loss (for WeTrain)
    if "best_loss" in b:
        a_best = min(a["losses"]) if a["losses"] else float("inf")
        print(f"{'Best train loss':<25} {a_best:>18.4f} {b['best_loss']:>18.4f} {b['best_loss'] - a_best:>+11.4f}")

    # Test accuracy
    delta_acc = b["test_acc"] - a["test_acc"]
    print(f"{'Test accuracy (%)':<25} {a['test_acc']:>18.2f} {b['test_acc']:>18.2f} {delta_acc:>+11.2f}")

    # Test loss
    delta_tloss = b["test_loss"] - a["test_loss"]
    print(f"{'Test loss':<25} {a['test_loss']:>18.4f} {b['test_loss']:>18.4f} {delta_tloss:>+11.4f}")

    # LR
    print(f"{'Final LR':<25} {a['final_lr']:>18.4f} {b['final_lr']:>18.4f} {'—':>12}")

    # WeTrain overhead
    if "events" in b:
        print(f"{'WeTrain events':<25} {'—':>18} {b['events']:>18d} {'—':>12}")

    # Convergence speed (steps to reach threshold)
    thresholds = [1.5, 1.0, 0.5]
    for thr in thresholds:
        a_steps = next((i for i, v in enumerate(a["losses"]) if v <= thr), None)
        b_steps = next((i for i, v in enumerate(b["losses"]) if v <= thr), None)
        a_str = str(a_steps + 1) if a_steps is not None else "N/A"
        b_str = str(b_steps + 1) if b_steps is not None else "N/A"
        print(f"{'Steps to loss <= ' + str(thr):<25} {a_str:>18} {b_str:>18} {'—':>12}")

    # Conclusion
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    if b["test_acc"] > a["test_acc"]:
        print(f"  ✅ WeTrain + Agents achieved HIGHER test accuracy ({b['test_acc']:.2f}% vs {a['test_acc']:.2f}%)")
    elif b["test_acc"] < a["test_acc"]:
        print(f"  ⚠️  WeTrain + Agents achieved LOWER test accuracy ({b['test_acc']:.2f}% vs {a['test_acc']:.2f}%)")
    else:
        print(f"  ➡️  Test accuracy is equal ({a['test_acc']:.2f}%)")

    overhead = b["time"] - a["time"]
    overhead_pct = (overhead / a["time"] * 100) if a["time"] > 0 else 0
    print(f"  ⏱️  WeTrain control plane overhead: {overhead:.1f}s ({overhead_pct:+.1f}%)")

    if b.get("best_loss", float("inf")) < min(a["losses"]):
        print(f"  ✅ WeTrain achieved better best loss ({b['best_loss']:.4f} vs {min(a['losses']):.4f})")
    else:
        print(f"  ➡️  Best loss comparable (A: {min(a['losses']):.4f}, B: {b.get('best_loss', 'N/A')})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Steps: {STEPS} (~{STEPS / 938:.2f} epochs)")
    print(f"Model: 2-layer MLP (784 -> 128 -> 10)")
    print(f"Optimizer: SGD(lr=0.1, momentum=0.9)")

    print("\nLoading MNIST...")
    train_loader, test_loader = build_data()
    print(f"  Train: {len(train_loader.dataset)}  Test: {len(test_loader.dataset)}")

    # Run A
    a = run_a_pure_pytorch(train_loader, test_loader, device)

    # Run B
    b = run_b_wetrain_agents(train_loader, test_loader, device)

    # Compare
    compare(a, b)


if __name__ == "__main__":
    main()
