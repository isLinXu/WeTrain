"""Chronological comparison of pooled and panel-wise promotion on UCI sensor drift."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from policy_transfer_data import checksum
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from torch import nn
from validate_policy_transfer import DivergedTrial, train

from wetrain import confirm_candidate, confirm_candidate_across_panels

ARCHIVE = "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"
FAMILIES = ("cosine", "onecycle", "fixed", "online")
RATES = (0.005, 0.015, 0.045, 0.135, 0.405)
CORE = (0.015, 0.045, 0.135)
MODELS = ("linear", "mlp", "deep")
BUDGETS = (12, 24)
SEARCH = tuple(range(9000, 9004))
CONFIRM = tuple(range(9100, 9106))
FINAL = tuple(range(9200, 9232))


def data(path, testing):
    if checksum(path, "sha256") != ARCHIVE:
        raise ValueError("Unexpected UCI sensor drift archive")
    with zipfile.ZipFile(path) as archive:
        batches = {}
        for i in range(1, 11 if testing else 7):
            with archive.open(f"Dataset/batch{i}.dat") as f:
                x, y = load_svmlight_file(f, n_features=128, zero_based=False, dtype=np.float32)
            batches[str(i)] = (x.toarray(), y.astype(np.int64) - 1)
    x, y = (np.concatenate([batches[str(i)][j] for i in (1, 2, 3)]) for j in range(2))
    fit, monitor = train_test_split(np.arange(len(y)), stratify=y, test_size=0.15, random_state=901)

    def transform(x):
        return np.sign(x) * np.log1p(np.abs(x))

    features = transform(x[fit])
    center, scale = features.mean(0), features.std(0).clip(1e-6)

    def encode(x, y):
        features = ((transform(x) - center) / scale).clip(-8, 8)
        return torch.from_numpy(features).cuda(), torch.from_numpy(y).cuda()

    panels = {name: encode(xb, yb) for name, (xb, yb) in batches.items() if int(name) >= 4}
    meta = dict(
        sizes={k: len(v[1]) for k, v in batches.items()},
        fit=len(fit),
        monitor=len(monitor),
        fit_sha256=hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),
    )
    return (encode(x[fit], y[fit]), encode(x[monitor], y[monitor])), panels, meta


def model(name):
    if name == "linear":
        return nn.Linear(128, 6)
    if name == "mlp":
        return nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6))
    return nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6))


def fits(fit, candidates, seeds, panels):
    result = {}
    for key, (arm, lr) in candidates.items():
        group = []
        for seed in seeds:
            try:
                record = fit(arm=arm, lr=lr, seed=seed, evaluation_panels=panels)
                if any(not math.isfinite(r["ce"]) for r in record["panels"].values()):
                    raise ValueError(f"Non-finite panel result for {key}/{seed}")
                group.append(record)
            except DivergedTrial as exc:
                group.append(exc.record)
        result[key] = group
    return result


def develop(fit, panels):
    grid = {f"{arm}-{lr}": (arm, lr) for arm in FAMILIES for lr in RATES}
    search = fits(fit, grid, SEARCH, {"4": panels["4"]})
    valid = [k for k, runs in search.items() if all("panels" in r for r in runs)]
    ranked = sorted(valid, key=lambda k: mean(r["panels"]["4"]["accuracy"] for r in search[k]), reverse=True)
    incumbent = next(k for k in ranked if grid[k][0] in FAMILIES[:2] and grid[k][1] in CORE)
    finalists = {arm: next(k for k in ranked if grid[k][0] == arm) for arm in FAMILIES}
    candidates = {k: grid[k] for k in dict.fromkeys([incumbent, *finalists.values()])}
    confirmation = fits(fit, candidates, CONFIRM, {p: panels[p] for p in ("5", "6")})
    if any("panels" not in r for runs in confirmation.values() for r in runs):
        raise ValueError("Finalist diverged during confirmation")

    def evaluate(k, seed, panel):
        return confirmation[k][seed - CONFIRM[0]]["panels"][panel]["accuracy"]

    weights = {p: len(panels[p][1]) for p in ("5", "6")}

    def pooled(k, seed):
        return sum(w * evaluate(k, seed, p) for p, w in weights.items()) / sum(weights.values())

    single, multiple = {}, {}
    for k in candidates:
        kwargs = dict(
            candidate=k, baseline=incumbent, direction="max", seeds=CONFIRM, min_wins=4, min_improvement=0.001
        )
        single[k] = confirm_candidate(**kwargs, evaluate=pooled)
        multiple[k] = confirm_candidate_across_panels(**kwargs, panels=("5", "6"), evaluate=evaluate)
    # The incumbent's zero gain is always feasible; ties keep its earlier position.
    pool_choice = max(
        (k for k in candidates if single[k]["selected"] == k), key=lambda k: single[k]["mean_gain"] or 0.0
    )
    robust = max(
        (k for k in candidates if multiple[k]["selected"] == k),
        key=lambda k: min(r["mean_gain"] or 0.0 for r in multiple[k]["panels"].values()),
    )
    choices = dict(
        incumbent=incumbent,
        expanded=ranked[0],
        pooled=pool_choice,
        panel=robust,
        native=next(k for k in ranked if grid[k][0] in FAMILIES[:2]),
        online=finalists["online"],
    )
    return dict(
        choices=choices,
        candidates=candidates,
        search=search,
        confirmation=confirmation,
        pooled_decisions=single,
        panel_decisions=multiple,
    )


def compare(records, choices):
    names = ("7", "8", "9", "10")

    def scores(label):
        runs = records[choices[label]]
        assert [r["seed"] for r in runs] == list(FINAL)
        return np.array([[r["panels"][p]["accuracy"] for p in names] for r in runs])

    means = {k: dict(zip(names, scores(k).mean(0).tolist(), strict=True)) for k in choices}
    rng = np.random.default_rng(9001)
    indices = rng.integers(len(FINAL), size=(5000, len(FINAL)))
    differences = {}
    for a, b in (
        ("panel", "incumbent"),
        ("panel", "expanded"),
        ("panel", "pooled"),
        ("panel", "native"),
        ("pooled", "expanded"),
        ("expanded", "incumbent"),
        ("online", "native"),
    ):
        delta = 100 * (scores(a) - scores(b))
        paired = delta.mean(1)
        differences[f"{a}/{b}"] = dict(
            mean_pp=float(paired.mean()),
            by_period_pp=delta.mean(0).tolist(),
            interval_pp=np.quantile(paired[indices].mean(1), [0.025, 0.975]).tolist(),
            wins=int((paired > 0).sum()),
            ties=int((paired == 0).sum()),
        )
    return dict(means=means, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["lock", "test"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    testing = args.phase == "test"
    lock_path = args.out / "gas_drift_lock.json"
    lock = json.loads(lock_path.read_text()) if testing else None
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts, panels, meta = data(args.data, testing)
    sources = {
        f: checksum(Path(__file__).parent / f, "sha256")
        for f in ("validate_gas_drift.py", "validate_policy_transfer.py", "../src/wetrain/research/confirmation.py")
    }
    if testing and (sources != lock["sources"] or meta["fit_sha256"] != lock["data"]["fit_sha256"]):
        raise ValueError("Protocol or split changed after locking")
    result = dict(
        data=meta,
        archive_sha256=ARCHIVE,
        sources=sources,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        conditions={},
    )
    if testing:
        result["lock_sha256"] = checksum(lock_path, "sha256")
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODELS:
            for epochs in BUDGETS:
                key = f"{name}-{epochs}"
                fit = partial(train, "drift", parts, Path(tmp), epochs=epochs, model_factory=partial(model, name))
                if testing:
                    decision = lock["conditions"][key]
                    records = fits(fit, decision["candidates"], FINAL, {p: panels[p] for p in ("7", "8", "9", "10")})
                    if any("panels" not in r for runs in records.values() for r in runs):
                        raise ValueError("Locked configuration diverged during testing")
                    entry = dict(records=records, **compare(records, decision["choices"]))
                else:
                    entry = develop(fit, panels)
                result["conditions"][key] = entry
    runs = [
        r
        for c in result["conditions"].values()
        for key in (("records",) if testing else ("search", "confirmation"))
        for group in c[key].values()
        for r in group
    ]
    result["attempts"] = len(runs)
    result["updates"] = sum(r["updates"] for r in runs)
    result["outcomes"] = dict(Counter(r.get("status", "completed") for r in runs))
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "result.json"
        out.write_text(json.dumps(result, allow_nan=False) + "\n")
        out.replace(args.out / f"gas_drift_{args.phase}.json")


if __name__ == "__main__":
    main()
