from __future__ import annotations

from random import Random

from wetrain import AdaptiveLRAgent, Experiment


def build_dataset() -> list[tuple[float, float]]:
    rng = Random(7)
    return [(x, (3.0 * x) + 2.0 + rng.uniform(-0.05, 0.05)) for x in [i / 10 for i in range(-20, 21)]]


def training_step(ctx):
    model = ctx.graph.get("linear_model").config
    optimizer = ctx.graph.get("optimizer").config
    lr = optimizer["learning_rate"]
    data = ctx.graph.get("toy_dataset").config["samples"]

    grad_w = 0.0
    grad_b = 0.0
    loss = 0.0
    for x, y in data:
        pred = (model["weight"] * x) + model["bias"]
        error = pred - y
        loss += error * error
        grad_w += 2.0 * error * x
        grad_b += 2.0 * error

    n = float(len(data))
    loss /= n
    grad_w /= n
    grad_b /= n

    model["weight"] -= lr * grad_w
    model["bias"] -= lr * grad_b

    return {
        "metrics": {
            "loss": loss,
            "gradient_norm": abs(grad_w) + abs(grad_b),
        },
        "diagnostics": {
            "weight": model["weight"],
            "bias": model["bias"],
        },
    }


def main() -> None:
    exp = (
        Experiment("linear-regression-mvp")
        .dataset("toy_dataset", samples=build_dataset())
        .model("linear_model", weight=0.0, bias=0.0)
        .optimizer("sgd", learning_rate=0.08)
        .metric("loss")
        .goal(primary_metric="loss", direction="min", target=0.002, max_steps=80)
        .agent(AdaptiveLRAgent(patience=4, reduce_factor=0.5, min_delta=1e-5))
        .runtime(training_step)
    )
    result = exp.run()

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"best_loss={result.state.best_metric:.6f}")
    print(f"final_lr={result.state.learning_rate:.6f}")
    print(f"weight={result.state.diagnostics['weight']:.4f}")
    print(f"bias={result.state.diagnostics['bias']:.4f}")
    print("timeline:")
    for line in result.events.timeline()[-6:]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
