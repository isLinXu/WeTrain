"""Real CPU JAX/Optax JIT updates: native, observed and Agent-controlled runs.

Install optional dependencies with pip install -e '.[jax]'. The loop owns model
parameters, optimizer updates and native state; WeTrain only observes and binds LR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wetrain import EarlyStoppingAgent, Experiment, InterventionPolicy, WarmupLRAgent
from wetrain.integrations import OptaxLoopAdapter


def train(root: Path, *, mode: str, optimizer: str = "sgd", steps: int = 6, max_calls: int = 1) -> dict:
    import jax
    import jax.numpy as jnp
    import optax

    params = {"weight": jnp.array([1.0, -0.5], dtype=jnp.float32), "bias": jnp.array(0.0, dtype=jnp.float32)}
    x = jnp.array([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]], dtype=jnp.float32)
    y = jnp.array([0.5, 1., 1.5, 0.5], dtype=jnp.float32)
    factory = optax.sgd if optimizer == "sgd" else optax.adamw
    kwargs = {"momentum": 0.9} if optimizer == "sgd" else {"weight_decay": 0.01}
    tx = optax.inject_hyperparams(factory)(learning_rate=0.1, **kwargs)
    live = {"optimizer_state": tx.init(params)}

    def loss_fn(weights):
        return jnp.mean((x @ weights["weight"] + weights["bias"] - y) ** 2)

    @jax.jit
    def native_step(weights, optimizer_state):
        loss, grads = jax.value_and_grad(loss_fn)(weights)
        updates, new_state = tx.update(grads, optimizer_state, weights)
        return optax.apply_updates(weights, updates), new_state, loss

    adapter = None
    if mode != "native":
        exp = (Experiment(f"optax-{optimizer}-{mode}").artifacts(root)
               .optimizer("optax", learning_rate=0.1).goal(max_steps=steps)
               .interventions(InterventionPolicy.learning_rate(max_calls=max_calls)))
        if mode == "agent":
            exp.agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
        elif mode == "stop":
            # Synthetic plateau is separate from the actual regression loss.
            exp.agent(EarlyStoppingAgent(metric="plateau_probe", patience=1, reset_on_lr_decay=False))
        adapter = OptaxLoopAdapter(
            exp.bridge(), get_optimizer_state=lambda: live["optimizer_state"],
            set_optimizer_state=lambda value: live.update(optimizer_state=value),
        )

    used_rates = []
    for step in range(1, steps + 1):
        used_rates.append(float(live["optimizer_state"].hyperparams["learning_rate"]))
        params, live["optimizer_state"], loss = native_step(params, live["optimizer_state"])
        if adapter is not None:
            result = adapter.report_step({"loss": float(loss), "plateau_probe": 1.0}, step=step)
            if result.should_stop:
                break
    if adapter is not None:
        adapter.finish()
    return {
        "parameters": {key: value.tolist() for key, value in params.items()},
        "optimizer_state_leaves": [value.tolist() for value in jax.tree.leaves(live["optimizer_state"])],
        "final_loss": float(loss_fn(params)), "steps": len(used_rates), "used_learning_rates": used_rates,
        "interventions": adapter.bridge.intervention_tracker.counts if adapter else {},
        "write_targets": [item.target for item in adapter.applied] if adapter else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/optax"))
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    args = parser.parse_args()
    try:
        import jax
        import optax
    except ImportError as exc:
        parser.exit(2, f"Optional dependency missing: {exc}. Install with pip install -e '.[jax]'.\n")
    reports = {mode: train(args.root, mode=mode, optimizer=args.optimizer) for mode in ("native", "observe", "agent", "stop")}
    assert reports["native"]["parameters"] == reports["observe"]["parameters"]
    assert reports["native"]["optimizer_state_leaves"] == reports["observe"]["optimizer_state_leaves"]
    assert reports["native"]["parameters"] != reports["agent"]["parameters"]
    assert reports["agent"]["interventions"] == {"adjust_learning_rate": 1}
    assert reports["stop"]["steps"] == 2
    print(json.dumps({"jax": jax.__version__, "optax": optax.__version__, "backend": jax.default_backend(),
                      "optimizer": args.optimizer, "runs": reports}, indent=2))


if __name__ == "__main__":
    main()
