"""Recompute per-arm statistics for the supplementary veRL experiments offline."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments/verl_runs.csv"


def groups() -> dict[tuple[str, str, str], dict[int, dict[str, str]]]:
    runs: dict[tuple[str, str, str], dict[int, dict[str, str]]] = defaultdict(dict)
    with RECORDS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["study"], row["fault"], row["arm"]
            seed = int(row["seed"])
            if seed in runs[key]:
                raise ValueError(f"Duplicate run for {key}, seed {seed}")
            runs[key][seed] = row
    return dict(runs)


def main() -> None:
    runs = groups()
    print(f"{sum(map(len, runs.values()))} completed runs. Two reported crashes have no final metrics.")
    print("study fault arm n accuracy(%) sample_SD(pp) effective(%) mean_KL vetoes/steps")
    for key, seeds in sorted(runs.items()):
        rows = seeds.values()
        acc = [100 * float(r["final_acc"]) for r in rows]
        sd = f"{stdev(acc):.2f}" if len(acc) > 1 else "NA"
        effective = mean(100 * float(r["effective_rollout_ratio"]) for r in rows)
        kl = mean(float(r["mean_kl"]) for r in rows)
        vetoes = sum(int(r["n_vetoes"]) for r in rows)
        steps = sum(int(r["steps"]) for r in rows)
        print(*key, len(acc), f"{mean(acc):.2f}", sd, f"{effective:.1f}", f"{kl:.5f}", f"{vetoes}/{steps}")


if __name__ == "__main__":
    main()
