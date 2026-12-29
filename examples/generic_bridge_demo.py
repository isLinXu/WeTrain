from __future__ import annotations

from random import Random

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent


def build_dataset() -> list[tuple[float, float]]:
    rng = Random(13)
    return [(x, (2.0 * x) - 1.0 + rng.uniform(-0.03, 0.03)) for x in [i / 10 for i in range(-20, 21)]]


def external_train_step(
    model: dict[str, float],
    samples: list[tuple[float, float]],
    learning_rate: float,
) -> dict[str, float]:
    grad_w = 0.0
    grad_b = 0.0
    loss = 0.0
    for x, y in samples:
        pred = (model["weight"] * x) + model["bias"]
        error = pred - y
        loss += error * error
        grad_w += 2.0 * error * x
        grad_b += 2.0 * error

    count = float(len(samples))
    loss /= count
    grad_w /= count
    grad_b /= count

    model["weight"] -= learning_rate * grad_w
    model["bias"] -= learning_rate * grad_b
    return {
        "loss": loss,
        "gradient_norm": abs(grad_w) + abs(grad_b),
    }


def main() -> None:
    samples = build_dataset()
    external_model = {"weight": 0.0, "bias": 0.0}
    experiment = (
        Experiment("generic-bridge-demo")
        .dataset("external_dataset", samples=samples)
        .model("external_model", **external_model)
        .optimizer("sgd", learning_rate=0.08)
        .goal(primary_metric="loss", direction="min", target=0.002, max_steps=80)
        .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=3, min_lr=1e-5, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=4, reduce_factor=0.5, min_delta=1e-5))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    bridge = experiment.bridge()

    for step in range(1, bridge.goal.max_steps + 1):
        lr = bridge.graph.get("optimizer").config["learning_rate"]
        metrics = external_train_step(external_model, samples, lr)
        bridge.graph.mutate_node("external_model", **external_model)
        result = bridge.observe_step(
            step=step,
            metrics=metrics,
            optimization={"learning_rate": lr},
            diagnostics=dict(external_model),
        )
        if result.should_stop:
            break

    final = bridge.finish()
    print(f"status={final.state.status}")
    print(f"final_loss={final.state.metric('loss'):.6f}")
    print(f"best_loss={final.state.best_metric:.6f}")
    print(f"final_lr={final.state.learning_rate:.6f}")
    print(f"weight={external_model['weight']:.4f}")
    print(f"bias={external_model['bias']:.4f}")
    print("timeline:")
    for line in final.events.timeline()[-8:]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
