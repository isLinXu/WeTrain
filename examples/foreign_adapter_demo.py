"""Demonstrate ForeignTrainerAdapter on a tiny external PyTorch loop."""

from __future__ import annotations

from types import SimpleNamespace

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent
from wetrain.integrations import PyTorchLoopAdapter


def main() -> None:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        has_torch = True
    except ImportError:
        has_torch = False

    exp = (
        Experiment("foreign-pytorch-demo")
        .artifacts("artifacts")
        .optimizer("sgd", learning_rate=0.08)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=40)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=2, min_lr=1e-5, max_lr=0.2)
        )
        .agent(AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=1e-4))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )

    if has_torch:
        torch.manual_seed(7)
        x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
        y = 2.0 * x + 0.25
        loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
        model = nn.Linear(1, 1)
        optimizer: object = torch.optim.SGD(model.parameters(), lr=0.08)
        loss_fn = nn.MSELoss()
        adapter = PyTorchLoopAdapter(bridge=exp.bridge(), optimizer=optimizer)

        step = 0
        for epoch in range(10):
            for inputs, targets in loader:
                step += 1
                optimizer.zero_grad(set_to_none=True)  # type: ignore[attr-defined]
                loss = loss_fn(model(inputs), targets)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                optimizer.step()  # type: ignore[attr-defined]

                result = adapter.report_step(
                    {"loss": float(loss.detach())},
                    step=step,
                    epoch=epoch,
                    learning_rate=optimizer.param_groups[0]["lr"],  # type: ignore[attr-defined]
                    grad_norm=grad_norm,
                )
                if result.should_stop:
                    break
            else:
                continue
            break
    else:
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.08}])
        adapter = PyTorchLoopAdapter(bridge=exp.bridge(), optimizer=optimizer)
        loss_val = 1.0
        for step in range(1, 20):
            lr_val = float(optimizer.param_groups[0]["lr"])  # type: ignore[attr-defined]
            loss_val = max(0.005, loss_val * (1.0 - 0.8 * lr_val))
            result = adapter.report_step(
                {"loss": loss_val},
                step=step,
                epoch=step // 4,
                learning_rate=lr_val,
                grad_norm=0.5,
            )
            if result.should_stop:
                break

    final = adapter.finish()
    print(f"status={final.state.status}")
    print(f"steps={final.state.step}")
    print(f"final_loss={final.state.metric('loss'):.6f}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.6f}")  # type: ignore[attr-defined]
    print("timeline:")
    for line in final.events.timeline()[-8:]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
