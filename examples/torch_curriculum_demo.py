from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import CurriculumAgent, HardSampleMiningAgent, TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(31)
    x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
    y = (1.1 * x) + 0.2
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    result = (
        TorchExperiment("torch-curriculum-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=12)
        .agent(CurriculumAgent(trigger_loss=0.05, difficulty_scale=0.5))
        .agent(HardSampleMiningAgent(trigger_loss=0.05, hard_sample_weight=2.0))
        .run()
    )

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"difficulty_scale={result.state.query('difficulty_scale')}")
    print(f"hard_sample_weight={result.state.query('hard_sample_weight')}")
    print("timeline:")
    for line in result.events.timeline():
        if "curriculum" in line or "hard-sample" in line:
            print(f"  {line}")


if __name__ == "__main__":
    main()
