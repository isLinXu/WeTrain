"""Equal-update, validation-selected LR comparison on two offline sklearn datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from scipy.stats import sem, t
from sklearn.datasets import load_diabetes, load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy

EPOCHS = 30
BATCH = 64
GRID = (0.003, 0.01, 0.03, 0.1)
POLICIES = ("fixed", "cosine", "plateau", "agent")
TUNING_SEEDS = (11, 23)
EVALUATION_SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)
SPLIT_SEED = 42


def data_split(task, split_seed):
    x, y = load_digits(return_X_y=True) if task == "digits" else load_diabetes(return_X_y=True, scaled=False)
    labels = y if task == "digits" else None
    development, test = train_test_split(np.arange(len(x)), test_size=0.2, random_state=split_seed, stratify=labels)
    train, valid = train_test_split(
        development,
        test_size=0.25,
        random_state=split_seed,
        stratify=None if labels is None else labels[development],
    )
    target_scale = 1.0
    if task == "digits":
        x = x / 16
        y = torch.tensor(y, dtype=torch.long)
    else:
        x = (x - x[train].mean(axis=0)) / x[train].std(axis=0)
        target_scale = float(y[train].std())
        y = torch.tensor((y - y[train].mean()) / target_scale, dtype=torch.float32).unsqueeze(1)
    x = torch.tensor(x, dtype=torch.float32)
    parts = [(x[idx], y[idx]) for idx in (train, valid, test)]
    return parts, target_scale


def run(
    task,
    parts,
    scale,
    root,
    policy,
    lr,
    seed,
    *,
    evaluate_test=False,
    replay=None,
    classes=None,
    cap=4,
    window=3,
    floor_divisor=16,
    cap_native=False,
    epochs=EPOCHS,
):
    (x, y), validation, test = parts
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed + 10000)
    if classes is None and task == "digits":
        classes = 10
    min_lr = lr / floor_divisor
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, classes or 1))
    loss_fn = nn.CrossEntropyLoss() if classes else nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    scheduler = None
    adapter = None
    if policy == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif policy == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=0.5,
            patience=window - 1,
            cooldown=1,
            threshold=1e-4,
            threshold_mode="abs",
            min_lr=min_lr,
        )
    elif policy in {"agent", "observe"}:
        exp = (
            Experiment(f"{task}-{policy}-{lr}-{seed}")
            .artifacts(root)
            .optimizer("sgd", learning_rate=lr)
            .goal(primary_metric="loss", max_steps=epochs)
            .interventions(InterventionPolicy.learning_rate(max_calls=cap, cooldown_steps=2, min_lr=min_lr, max_lr=lr))
        )
        if policy == "agent":
            exp.agent(AdaptiveLRAgent(patience=window - 1, window=window, reduce_factor=0.5, min_lr=min_lr))
        adapter = exp.foreign_adapter(optimizer=optimizer)

    used_lrs, val_losses = [], []
    updates = 0
    native_cuts = 0
    for epoch in range(epochs):
        if replay is not None:
            optimizer.param_groups[0]["lr"] = replay[epoch]
        epoch_lr = optimizer.param_groups[0]["lr"]
        used_lrs.append(epoch_lr)
        for indices in torch.randperm(len(x), generator=batches).split(BATCH):
            optimizer.zero_grad()
            loss_fn(model(x[indices]), y[indices]).backward()
            assert optimizer.param_groups[0]["lr"] == epoch_lr
            optimizer.step()
            updates += 1
        with torch.no_grad():
            validation_loss = float(loss_fn(model(validation[0]), validation[1]))
        assert math.isfinite(validation_loss)
        val_losses.append(validation_loss)
        if adapter is not None:
            result = adapter.report_step(
                {"loss": validation_loss},
                step=epoch + 1,
                learning_rate=epoch_lr,
                run_agents=policy == "agent" and epoch + 1 < epochs,
                save_checkpoint=False,
            )
            assert result.should_stop == (epoch + 1 == epochs)
        if scheduler is not None and epoch + 1 < epochs:
            if policy == "plateau":
                if not cap_native or native_cuts < cap:
                    scheduler.step(validation_loss)
                    native_cuts += int(optimizer.param_groups[0]["lr"] < epoch_lr)
            else:
                scheduler.step()

    calls = 0
    if adapter is not None:
        calls = adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0)
        adapter.finish()
    if policy in {"observe", "agent"}:
        assert calls == sum(a != b for a, b in pairwise(used_lrs))
    assert updates == epochs * math.ceil(len(x) / BATCH)

    digest = hashlib.sha256()
    for param in model.parameters():
        digest.update(param.detach().numpy().tobytes())
        digest.update(optimizer.state[param]["momentum_buffer"].numpy().tobytes())
    result = dict(lrs=used_lrs, validation=val_losses, updates=updates, digest=digest.hexdigest(), calls=calls)
    if evaluate_test:
        with torch.no_grad():
            prediction = model(test[0])
            loss = float(loss_fn(prediction, test[1]))
            result["test_primary"] = loss if classes else math.sqrt(loss) * scale
            if classes:
                result["accuracy"] = float((prediction.argmax(dim=1) == test[1]).double().mean())
    return result


def experiment(task, root, split_seed):
    parts, scale = data_split(task, split_seed)
    trials = []
    chosen = {}
    scores = {}
    for policy in POLICIES:
        candidates = {}
        for lr in GRID:
            values = [run(task, parts, scale, root, policy, lr, seed)["validation"][-1] for seed in TUNING_SEEDS]
            candidates[lr] = statistics.mean(values)
            trials.append(dict(policy=policy, lr=lr, final_validation_losses=values))
        chosen[policy] = min(candidates, key=candidates.get)
        scores[policy] = candidates[chosen[policy]]
    native = min(POLICIES[:-1], key=scores.get)
    print(task, "locked", chosen, "native comparator", native, flush=True)
    runs = []
    for seed in EVALUATION_SEEDS:
        arms = {p: run(task, parts, scale, root, p, chosen[p], seed, evaluate_test=True) for p in POLICIES}
        for control, target in (("observe", "fixed"), ("replay", "agent")):
            reference = arms[target]
            other = run(
                task,
                parts,
                scale,
                root,
                control,
                chosen[target],
                seed,
                evaluate_test=True,
                replay=reference["lrs"] if control == "replay" else None,
            )
            for key in ("digest", "lrs", "validation", "test_primary", "updates"):
                assert reference[key] == other[key], (task, seed, control, key)
            arms[control] = other
        # Exploratory comparison when tuning selected different initial rates.
        if chosen[native] != chosen["agent"]:
            arms["native_at_agent_lr"] = run(
                task, parts, scale, root, native, chosen["agent"], seed, evaluate_test=True
            )
        runs.append(dict(seed=seed, arms=arms))
    deltas = [r["arms"]["agent"]["test_primary"] - r["arms"][native]["test_primary"] for r in runs]
    mean = statistics.mean(deltas)
    margin = float(t.ppf(0.975, len(deltas) - 1) * sem(deltas))
    return dict(
        split_sizes=[len(x) for x, _ in parts],
        trials=trials,
        selected_lrs=chosen,
        native_comparator=native,
        runs=runs,
        mean_delta=mean,
        paired_t95=[mean - margin, mean + margin],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="wetrain-lr-study-") as directory:
        data = {task: experiment(task, Path(directory), args.split_seed) for task in ("digits", "diabetes")}
    report = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        device="cpu",
        split_seed=args.split_seed,
        epochs=EPOCHS,
        batch=BATCH,
        tuning_seeds=TUNING_SEEDS,
        evaluation_seeds=EVALUATION_SEEDS,
        tasks=data,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
