"""Compare governed LR budgets and native plateau scheduling on fresh data."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import sklearn
import torch
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import StratifiedKFold, train_test_split
from validate_lr_effectiveness import BATCH, EPOCHS, run

LR = 0.03
SPLIT = 20261119
CAPS = (2, 4, 8)
WINDOWS = (3, 6, 9)
POLICIES = ("agent", "plateau")
TUNE = (211, 223)
EVAL = (307, 311, 313, 317, 331, 337, 347, 349)


def sample(task, fold):
    loader = {"wine": load_wine, "breast_cancer": load_breast_cancer}[task]
    x, y = loader(return_X_y=True)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT)
    dev, test = list(folds.split(x, y))[fold]
    train, val = train_test_split(dev, test_size=0.25, random_state=SPLIT + fold, stratify=y[dev])
    sigma = x[train].std(axis=0)
    features = torch.tensor((x - x[train].mean(axis=0)) / np.where(sigma > 0, sigma, 1), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    indices = {"train": train.tolist(), "validation": val.tolist(), "test": test.tolist()}
    return [(features[i], labels[i]) for i in (train, val, test)], len(np.unique(y)), indices


def evaluate(task, fold, long_run):
    epochs = 90 if long_run else EPOCHS
    parts, classes, indices = sample(task, fold)

    def trial(policy, cap, window, seed, test=False):
        # A fresh artifact directory isolates each run's experiment memory.
        with TemporaryDirectory(prefix="wetrain-budget-") as scratch:
            record = run(
                task,
                parts,
                1.0,
                Path(scratch),
                policy,
                LR,
                seed,
                classes=classes,
                cap=cap,
                window=window,
                floor_divisor=1024,
                cap_native=True,
                epochs=epochs,
                evaluate_test=test,
            )
        cuts = [i + 1 for i in range(1, epochs) if record["lrs"][i] != record["lrs"][i - 1]]
        assert len(cuts) <= cap
        for i in cuts:
            assert record["lrs"][i - 1] == record["lrs"][i - 2] * 0.5
        if policy == "agent":
            assert record["calls"] == len(cuts)
        return {
            "validation_ce": record["validation"][-1],
            "updates": record["updates"],
            "cuts": cuts,
            "digest": record["digest"],
            **({"test_ce": record["test_primary"], "accuracy": record["accuracy"]} if test else {}),
        }

    configs = list(product(POLICIES, CAPS, WINDOWS))
    if long_run:
        configs = [("agent", 4, 3), ("agent", 8, 3), ("agent", 4, 6), ("plateau", 4, 3)]
    tuning = []
    selected = {}
    tuning_grid = [] if long_run else product(POLICIES, CAPS)
    for policy, cap in tuning_grid:
        losses = {}
        for window in WINDOWS:
            values = [trial(policy, cap, window, s)["validation_ce"] for s in TUNE]
            losses[window] = statistics.mean(values)
            tuning.append(dict(policy=policy, cap=cap, window=window, validation_ce=values))
        selected[f"{policy}-{cap}"] = min(losses, key=losses.get)
    print(task, fold, "locked", selected, flush=True)
    runs = []
    for seed in EVAL:
        arms = {f"{policy}-{cap}-{window}": trial(policy, cap, window, seed, True) for policy, cap, window in configs}
        arms["fixed"] = trial("fixed", 0, 3, seed, True)
        for policy, window in product(POLICIES, WINDOWS):
            for low, high in ((2, 4), (4, 8)):
                if (policy, low, window) not in configs or (policy, high, window) not in configs:
                    continue
                a, b = (arms[f"{policy}-{cap}-{window}"] for cap in (low, high))
                assert b["cuts"][:low] == a["cuts"]
                if len(b["cuts"]) <= low:
                    assert a == b
        runs.append(dict(seed=seed, arms=arms))
    return dict(task=task, fold=fold, indices=indices, tuning=tuning, selected=selected, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-run", action="store_true", help="Run the fixed 90-epoch follow-up without retuning.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        split_seed=SPLIT,
        lr=LR,
        epochs=90 if args.long_run else EPOCHS,
        batch=BATCH,
        tuning_seeds=() if args.long_run else TUNE,
        evaluation_seeds=EVAL,
        tasks=[evaluate(task, args.fold, args.long_run) for task in ("wine", "breast_cancer")],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
