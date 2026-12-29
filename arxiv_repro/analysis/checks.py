"""Recompute seed tests and verify the timing summaries without PyTorch."""

import itertools
import json
from pathlib import Path

import numpy as np

root = Path.cwd()


def read(name):
    return json.loads((root / name).read_text())


def exact(delta):
    d = np.array(delta, dtype=int)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return np.mean(abs(signs @ d) >= abs(d.sum()))


raw = read("schedulers.json")["ddpm_10seed"]["raw_mse"]
pvalues = {}
for name, values in raw.items():
    print(name, np.mean(values), np.std(values, ddof=1))
    if name != "wetrain":
        pvalues[name] = exact(np.rint((np.array(raw["wetrain"]) - values) * 100000))
adj = 0
for i, (name, p) in enumerate(sorted(pvalues.items(), key=lambda pair: pair[1])):
    adj = min(1, max(adj, (3 - i) * p))
    if name == "cosine":
        assert p == 0.0390625 and adj == 0.1171875
    print(name, "raw", p, "Holm", adj)
scores = read("paired.json")["4B"]["summary"]
d = np.array(scores["wetrain_no_surprisal"]["seeds"]) - scores["grpo"]["seeds"]
print("4B seed deltas", d, "p", exact(np.rint(d * 128 / 100)))
assert exact(np.rint(d * 128 / 100)) == 0.5
g = read("gloo.json")
assert g["vetoes"] == 756
for method in ("flag", "gate"):
    row = g[method]
    assert len(row["samples_us"]) == g["steps"] == 1008
    stats = np.percentile(row["samples_us"], [50, 95])
    np.testing.assert_allclose(stats, [row["median_us"], row["p95_us"]])
    print(method, "us", stats)
