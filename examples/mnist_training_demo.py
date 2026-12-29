"""WeTrain MNIST Training — MLP classifier with full epoch evaluation.

Demonstrates WeTrain TorchExperiment on a real MNIST dataset:
- 2-layer MLP (784 -> 128 -> 10)
- SGD with momentum on MPS (Mac GPU)
- 2 epochs with per-epoch test accuracy
- Agent supervision: AdaptiveLR + GradientHealth + EarlyStopping

Usage:
    PYTHONPATH=src .venv/bin/python examples/mnist_training_demo.py
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from wetrain import (
    AdaptiveLRAgent,
    Callback,
    EarlyStoppingAgent,
    GradientHealthAgent,
    MemoryAgent,
    ReportAgent,
    TorchExperiment,
)

BATCH_SIZE = 64
STEPS_PER_EPOCH = 938


def build_loaders(batch_size=BATCH_SIZE):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1)),  # flatten 28x28 -> 784
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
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


class EpochEval(Callback):
    def __init__(self, test_loader):
        self.test_loader = test_loader

    def on_epoch_end(self, runtime):
        model = runtime.backend.model if runtime.backend else None
        if model is None:
            return
        acc, loss = evaluate(model, self.test_loader)
        print(f"    [Epoch {runtime.state.epoch}] test_acc={acc:.2f}%  test_loss={loss:.4f}")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

    print("Loading MNIST...")
    train_loader, test_loader = build_loaders()
    print(f"  Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches")
    print(f"  Test:  {len(test_loader.dataset)} samples, {len(test_loader)} batches")

    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).to(device)
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    print("\n" + "=" * 60)
    print("WeTrain MNIST Training (2 epochs)")
    print("=" * 60)

    t0 = time.monotonic()
    result = (
        TorchExperiment("mnist-mlp-2epoch")
        .torch(model=model, optimizer=optimizer, dataloader=train_loader, loss_fn=loss_fn)
        .goal(
            primary_metric="loss",
            direction="min",
            target=0.01,
            max_steps=STEPS_PER_EPOCH * 2,
            steps_per_epoch=STEPS_PER_EPOCH,
        )
        .agent(AdaptiveLRAgent())
        .agent(GradientHealthAgent(max_gradient_norm=50.0))
        .agent(EarlyStoppingAgent(metric="loss", patience=STEPS_PER_EPOCH))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .callbacks(EpochEval(test_loader))
        .run()
    )
    elapsed = time.monotonic() - t0

    print("\n" + "=" * 60)
    print("Result")
    print("=" * 60)
    print(f"  status:      {result.state.status}")
    print(f"  steps:       {result.state.step}")
    print(f"  epochs:      {result.state.epoch}")
    print(f"  time:        {elapsed:.1f}s")
    print(f"  best_loss:   {result.state.best_metric:.6f}")
    print(f"  final_loss:  {result.state.metric('loss'):.6f}")
    print(f"  final_lr:    {result.graph.get('optimizer').config['learning_rate']}")

    print("\nFinal test evaluation...")
    acc, loss = evaluate(model, test_loader)
    print(f"  accuracy:    {acc:.2f}%")
    print(f"  loss:        {loss:.4f}")

    print(f"\n  events:      {len(result.events.events)}")
    print(f"  report:      {result.report is not None}")


if __name__ == "__main__":
    main()
