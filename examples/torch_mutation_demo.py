from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import FreezeModuleAgent, MemoryAgent, TorchExperiment, UnfreezeModuleAgent


def build_dataloader() -> DataLoader:
    torch.manual_seed(19)
    x = torch.linspace(-1.0, 1.0, 96).unsqueeze(1)
    y = (1.8 * x) + 0.4 + (torch.sign(x) * 0.15)
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)


def main() -> None:
    model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    result = (
        TorchExperiment("torch-mutation-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
        )
        .goal(primary_metric="loss", direction="min", target=0.04, max_steps=30)
        .agent(FreezeModuleAgent(module_names=["0"], loss_threshold=0.35))
        .agent(UnfreezeModuleAgent(module_names=["0"], loss_threshold=0.12))
        .agent(MemoryAgent())
        .run()
    )

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"trainable_parameter_count={result.state.metric('trainable_parameter_count'):.0f}")
    print(f"frozen_parameters={result.state.query('frozen_parameters')}")
    print(f"unfrozen_parameters={result.state.query('unfrozen_parameters')}")
    print(f"activation_abs_mean={result.state.query('activation_abs_mean'):.6f}")
    print(f"optimizer_param_groups={result.state.query('optimizer_param_groups'):.0f}")
    print("timeline:")
    for line in result.events.timeline():
        if "freeze" in line or "unfreeze" in line:
            print(f"  {line}")


if __name__ == "__main__":
    main()
