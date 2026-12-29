from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import InjectLoRAAgent, MemoryAgent, RemoveLoRAAgent, TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(23)
    x = torch.linspace(-1.0, 1.0, 72).unsqueeze(1)
    y = (1.4 * x) + 0.25 + (torch.sign(x) * 0.08)
    return DataLoader(TensorDataset(x, y), batch_size=12, shuffle=False)


def main() -> None:
    model = nn.Sequential(nn.Linear(1, 6), nn.Tanh(), nn.Linear(6, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    result = (
        TorchExperiment("torch-lora-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
        )
        .goal(primary_metric="loss", direction="min", target=0.03, max_steps=40)
        .agent(InjectLoRAAgent(module_names=["2"], loss_threshold=0.08, rank=2, alpha=1.0))
        .agent(RemoveLoRAAgent(module_names=["2"], loss_threshold=0.03))
        .agent(MemoryAgent())
        .run()
    )

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"adapter_parameter_count={result.state.metric('adapter_parameter_count'):.0f}")
    print(f"active_adapters={result.state.query('active_adapters')}")
    print(f"injected_adapters={result.state.query('injected_adapters')}")
    print(f"removed_adapters={result.state.query('removed_adapters')}")
    print("timeline:")
    for line in result.events.timeline():
        if "inject" in line or "remove" in line:
            print(f"  {line}")


if __name__ == "__main__":
    main()
