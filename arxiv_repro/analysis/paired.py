"""Recompute Tables 10 and 11 contrasts from per-item evaluation files."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

here = Path.cwd()
file = here / "items.csv"
prefix = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "cloud_runs"
studies = {
    "4B": ["qwen35_4b_seed42_v3", "qwen35_4b_seed43", "qwen35_4b_seed44"],
    "35B": [f"qwen4_35b_lr1e5_n128_seed{i}" for i in (42, 43, 44)],
    "35B-high": ["qwen4_35b_seed42"],
    "27B": ["qwen38_27b_lr1e5_n128_seed42"],
    "fixed": [f"qwen35_4b_ablation_seed{i}" for i in (42, 43, 44)],
    "long": ["qwen35_4b_longhorizon_24s_seed42"],
}
curr = "wetrain_no_surprisal"
hybrid = "wetrain_icvl_hybrid"


if "--4b-only" in sys.argv:
    studies = {"4B": studies["4B"]}


def extract():
    for study, dirs in studies.items():
        arms = ["base", "grpo", curr]
        if study in ("4B", "35B-high"):
            arms += ["dapo_dynamic", hybrid]
        if study == "fixed":
            arms = ["base", "curr_fixed_g", "dr_grpo"]
        for seed, folder in enumerate(dirs, 42):
            for arm in arms:
                data = (prefix / folder / (arm + "_eval.jsonl")).read_text()
                for line in data.splitlines():
                    r = json.loads(line)
                    assert r["total_samples"] == 2 and r["correct_count"] / 2 == r["pass_rate"]
                    yield study, seed, arm, r["problem_id"], r["correct_count"], r["mean_tokens"], r["truncation_rate"]


def test(d, denom):
    # Count every sign assignment exactly, retaining ties in the two-sided tail.
    distribution = Counter({0: 1})
    for x in d.tolist():
        nxt = Counter()
        for v, n in distribution.items():
            nxt[v + x] += n
            nxt[v - x] += n
        distribution = nxt
    p = sum(n for v, n in distribution.items() if abs(v) >= abs(d.sum())) / 2 ** len(d)
    rng = np.random.default_rng(42)
    boot = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(axis=1) * 100 / denom
    return dict(
        pp=float(d.mean() * 100 / denom),
        ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        exact=p,
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def write_items():
    rows = list(extract())
    with file.open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow("study seed arm id correct_of_two mean_tokens truncation".split())
        w.writerows(rows)


write_items()
data = {}
with file.open() as f:
    for r in csv.DictReader(f):
        group = data.setdefault(r["study"], {}).setdefault(r["arm"], {}).setdefault(int(r["seed"]), {})
        assert r["id"] not in group
        group[r["id"]] = [int(r["correct_of_two"]), float(r["mean_tokens"]), float(r["truncation"])]
output = {}
scores = {}
for study, arms in data.items():
    summaries = {}
    s = {}
    comparisons = {}
    for arm, byseed in arms.items():
        assert sorted(byseed) == list(range(42, 42 + len(studies[study])))
        for group in byseed.values():
            assert sorted(group) == [f"math500_test_{i:04d}" for i in range(320, 384)]
        arr = np.array([[g[i] for i in sorted(g)] for _, g in sorted(byseed.items())])
        s[arm] = arr[:, :, 0].astype(int).sum(axis=0)
        acc = arr[:, :, 0].mean(axis=1) * 50
        summaries[arm] = dict(
            mean=float(acc.mean()),
            sd=float(acc.std(ddof=1)) if len(acc) > 1 else None,
            seeds=acc.tolist(),
            tokens=float(arr[:, :, 1].mean()),
            trunc_pct=float(100 * arr[:, :, 2].mean()),
        )
    scores[study] = s
    for x in s:
        for y in s:
            if x != y and (x == curr or y == "base" or (x == "dapo_dynamic" and y == "grpo")):
                comparisons[x + "-" + y] = test(s[x] - s[y], 2 * len(studies[study]))
    output[study] = dict(summary=summaries, contrasts=comparisons)
a = scores["4B"]
if "fixed" in scores:
    b = scores["fixed"]
    output["session_shift"] = test(b["base"] - a["base"], 6)
    for arm in ("curr_fixed_g", "dr_grpo"):
        output["DiD_" + arm] = test((a[curr] - a["base"]) - (b[arm] - b["base"]), 6)
family = [output["4B"]["contrasts"][curr + "-" + k] for k in ("grpo", "dapo_dynamic", hybrid)]
prev = 0
for i, row in enumerate(sorted(family, key=lambda r: r["exact"])):
    prev = min(1, max(prev, row["exact"] * (3 - i)))
    row["holm"] = prev
(here / "paired.json").write_text(json.dumps(output, indent=2) + "\n")
for k in studies:
    for x, y in output[k]["summary"].items():
        print(k, x, *(round(v, 4) for v in [y["mean"], y["sd"] or 0, y["tokens"], y["trunc_pct"]]))
    for name, r in output[k]["contrasts"].items():
        print(name, round(r["pp"], 3), round(r["exact"], 6), np.round(r["ci"], 2), r.get("holm", ""))
for k in list(output)[-3:]:
    print(k, output[k])
