from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import AdaptiveLRAgent, MemoryAgent, ReportAgent, TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(7)
    x = torch.linspace(-2.0, 2.0, 64).unsqueeze(1)
    noise = torch.randn_like(x) * 0.05
    y = (3.0 * x) + 2.0 + noise
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=16, shuffle=True)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
    dataloader = build_dataloader()
    loss_fn = nn.MSELoss()

    result = (
        TorchExperiment("torch-linear-regression")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=loss_fn,
            device="cpu",
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=60)
        .agent(AdaptiveLRAgent(patience=4, reduce_factor=0.5, min_delta=1e-4))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .run()
    )

    print(result.report.summary if result.report else "no report")
    print(f"weight={model.weight.detach().item():.4f}")
    print(f"bias={model.bias.detach().item():.4f}")
    print("timeline:")
    for line in result.events.timeline()[-6:]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
