"""Prospective occupancy selection with explicit support for all four target labels."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from policy_transfer_data import checksum
from validate_gas_drift import CONFIRM, CORE, FAMILIES, FINAL, RATES, SEARCH, fits
from validate_policy_transfer import train
from validate_room_drift import ARCHIVE, DECEMBER, TEST_DATES, model

from wetrain import classification_panel_score, confirm_candidate

LABELS = ("0", "1", "2", "3")


def data(path, testing):
    if checksum(path, "sha256") != ARCHIVE:
        raise ValueError("Unexpected room dataset")
    groups = defaultdict(list)
    with zipfile.ZipFile(path) as archive, archive.open("Occupancy_Estimation.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f))
        for r in reader:
            date = r["Date"]
            if date not in DECEMBER and not (testing and date in TEST_DATES):
                continue
            if date in ("2017/12/22", "2017/12/23"):
                h, m, _ = map(int, r["Time"].split(":"))
                minute = h * 60 + m
                if not 1 <= minute % 10 < 9:
                    continue
                fold = minute // 10 % 8
                group = ("fit", "fit", "fit", "fit", "monitor", "rank", "qual", "qual")[fold]
            elif date in TEST_DATES:
                group = "future"
            else:
                group = "rank_recent" if date == "2017/12/24" else "qual_recent"
            x = [float(x) for k, x in r.items() if k not in ("Date", "Time", "Room_Occupancy_Count")]
            groups[group].append((x, int(r["Room_Occupancy_Count"])))
    fit_x = np.array([x for x, y in groups["fit"]], dtype=np.float32)
    center, scale = fit_x.mean(0), fit_x.std(0).clip(1e-6)

    def encode(group):
        x, y = zip(*groups[group], strict=True)
        return torch.from_numpy(((np.array(x, dtype=np.float32) - center) / scale).clip(-8, 8)).cuda(), torch.tensor(
            y, device="cuda"
        )

    def by_class(x, y):
        return {str(k): (x[y == k], y[y == k]) for k in y.unique().tolist()}

    panels = {}
    for stage in ("rank", "qual"):
        # Historical held-out occupied examples supplement the more recent observations.
        x, y = encode(stage)
        recent, labels = encode(stage + "_recent")
        assert labels.unique().tolist() == [0]
        panels[stage] = by_class(torch.cat((recent, x[y != 0])), torch.cat((labels, y[y != 0])))
    if testing:
        panels["future"] = by_class(*encode("future"))
    support = {stage: {k: len(v[1]) for k, v in ps.items()} for stage, ps in panels.items()}
    return (
        (encode("fit"), encode("monitor")),
        panels,
        support,
        hashlib.sha256(fit_x.tobytes() + np.array([y for x, y in groups["fit"]], dtype="<i8").tobytes()).hexdigest(),
    )


def score(record, counts):
    hits = {k: round(counts[k] * r["accuracy"]) for k, r in record["panels"].items()}
    summary = classification_panel_score(required_labels=LABELS, totals=counts, correct=hits)
    return dict(
        recent=summary["recalls"].get("0"),
        micro=summary["accuracy"],
        macro=summary["balanced_accuracy"],
        recalls=summary["recalls"],
    )


def develop(fit, panels, counts):
    grid = {f"{arm}-{lr}": (arm, lr) for arm in FAMILIES for lr in RATES}
    search = fits(fit, grid, SEARCH, panels["rank"])
    viable = [k for k, group in search.items() if all("panels" in r for r in group)]

    def rank(metric):
        return sorted(viable, key=lambda k: mean(score(r, counts["rank"])[metric] for r in search[k]), reverse=True)

    incumbent = next(k for k in rank("recent") if grid[k][0] in FAMILIES[:2] and grid[k][1] in CORE)
    native = next(k for k in rank("macro") if grid[k][0] in FAMILIES[:2])
    best = {m: rank(m)[0] for m in ("recent", "micro", "macro")}
    finalists = {k: grid[k] for k in dict.fromkeys([incumbent, native, *best.values()])}
    qual = fits(fit, finalists, CONFIRM, panels["qual"])
    decisions = {}
    for m, k in best.items():

        def evaluate(name, seed, metric=m):
            return score(qual[name][seed - CONFIRM[0]], counts["qual"])[metric]

        decisions[m] = confirm_candidate(
            candidate=k,
            baseline=incumbent,
            direction="max",
            seeds=CONFIRM,
            evaluate=evaluate,
            min_wins=4,
            min_improvement=0.001,
        )
    choices = {m: d["selected"] for m, d in decisions.items()}
    choices.update(incumbent=incumbent, native=native)
    return dict(search=search, confirmation=qual, decisions=decisions, choices=choices, grid=finalists)


def test(fit, panels, counts, lock):
    choices = lock["choices"]
    candidates = {k: lock["grid"][k] for k in dict.fromkeys(choices.values())}
    records = fits(fit, candidates, FINAL, panels["future"])
    metrics = {k: [score(r, counts["future"]) for r in records[v]] for k, v in choices.items()}
    indices = np.random.default_rng(9001).integers(len(FINAL), size=(5000, len(FINAL)))
    comparisons = {}
    for label in ("recent", "micro", "incumbent", "native"):
        result = {}
        for metric in ("micro", "macro"):
            both = [(a[metric], b[metric]) for a, b in zip(metrics["macro"], metrics[label], strict=True)]
            if any(a is None or b is None for a, b in both):
                result[metric] = None
                continue
            d = np.array([100 * (a - b) for a, b in both])
            result[metric] = dict(
                mean_pp=float(d.mean()),
                interval_pp=np.quantile(d[indices].mean(1), [0.025, 0.975]).tolist(),
                wins=int((d > 0).sum()),
            )
        comparisons[f"macro/{label}"] = result
    return dict(records=records, metrics=metrics, comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("lock", "test"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    testing = args.phase == "test"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts, panels, counts, fit_sha = data(args.data, testing)
    lock_path = args.out / "room_coverage_lock.json"
    sources = {
        f: checksum(Path(__file__).parent / f, "sha256")
        for f in (
            "validate_room_coverage.py",
            "validate_room_drift.py",
            "validate_policy_transfer.py",
            "validate_gas_drift.py",
            "../src/wetrain/research/classification.py",
            "../src/wetrain/research/confirmation.py",
        )
    }
    result = dict(
        support=counts,
        fit_sha256=fit_sha,
        fit=len(parts[0][1]),
        monitor=len(parts[1][1]),
        sources=sources,
        archive_sha256=ARCHIVE,
        conditions={},
    )
    if testing:
        lock = json.loads(lock_path.read_bytes())
        assert lock["sources"] == sources and lock["fit_sha256"] == fit_sha
        result["lock_sha256"] = checksum(lock_path, "sha256")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("linear", "mlp"):
            fit = partial(train, "room-covered", parts, Path(tmp), epochs=12, model_factory=partial(model, name))
            result["conditions"][name] = (
                test(fit, panels, counts, lock["conditions"][name]) if testing else develop(fit, panels, counts)
            )
    groups = ("records",) if testing else ("search", "confirmation")
    runs = [r for c in result["conditions"].values() for k in groups for g in c[k].values() for r in g]
    result.update(
        attempts=len(runs),
        updates=sum(r["updates"] for r in runs),
        outcomes=dict(Counter(r.get("status", "completed") for r in runs)),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "result.json"
        out.write_text(json.dumps(result, allow_nan=False) + "\n")
        out.replace(args.out / f"room_coverage_{args.phase}.json")


if __name__ == "__main__":
    main()
