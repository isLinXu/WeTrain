"""Cross-check printed SFT and TRL aggregate rows against the numeric archive."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from sys import argv

root = Path.cwd()
groups = defaultdict(list)
with (root / "runs.csv").open() as f:
    for r in csv.DictReader(f):
        groups[r["suite"], r["scenario"], r["arm"]].append(r)


def agg(g, k, fn=mean):
    return fn(float(t[k]) for t in g)


def fmt(g, k, d=2, m=1):
    return f"{agg(g, k) * m:.{d}f}" + (r"\pm" + f"{agg(g, k, stdev) * m:.{d}f}" if len(g) > 1 else "")


checks = []
for scene in ("lr_high", "lr_low", "corrupt", "healthy"):
    for arm in ("none", "rule", "random", "llm_governed", "llm_governed_clamp", "llm_ungoverned"):
        g = groups["sft", scene, arm]
        assert len(g) == 3
        row = [
            fmt(g, "validation_nll", 4),
            fmt(g, "accuracy", 2, 100),
            " / ".join(f"{agg(g, k):.1f}" for k in ("holds", "lr_changes", "rollbacks")),
        ]
        if arm in ("random", "llm_governed", "llm_governed_clamp"):
            row.append(" & " + str(int(agg(g, "rejections", sum))) + " & ")
        if arm == "llm_governed_clamp":
            row.append(" & " + str(int(agg(g, "clamp_actions", sum))) + r" \\")
        checks.append(row)
for (mode, fault, arm), g in groups.items():
    if mode == "sft":
        continue
    row = [
        mode.upper(),
        arm.capitalize(),
        fault.capitalize() if fault != "nan" else r"\code{NaN}",
        fmt(g, "accuracy", 2, 100),
    ]
    assert len(g) == (3 if mode == "fsdp" and fault != "nan" else 1)
    if mode == "ddp":
        assert int(g[0]["split_steps"]) == (3 if arm == "independent" else 0)
        if arm == "wetrain":
            assert float(g[0]["final_max_diff"]) == 0
        else:
            assert f"{float(g[0]['final_max_diff']):.2e}" == ("4.61e-05" if arm == "independent" else "9.91e-05")
    if arm == "wetrain":
        assert all(int(v["detected_steps"]) == (0 if fault == "none" else 3) and int(v["other_vetoes"]) == 0 for v in g)
        row[1] = "WeTrain"
    if arm == "wetrain":
        row.append(f"{agg(g, 'barrier_ms'):.2f}")
    checks.append(row)
hard = [t for (mode, fault, arm), g in groups.items() if arm == "llm_governed" for t in g]
assert (agg(hard, "proposals", sum), agg(hard, "rejections", sum)) == (33, 23)
assert agg(groups["sft", "lr_high", "llm_governed"], "rejections", sum) == 19
assert sum(map(len, groups.values())) == 88
if len(argv) > 1:
    lines = Path(argv[1]).read_text().splitlines()
    missing = [row for row in checks if not any(all(x in line for x in row) for line in lines)]
    assert not missing, missing
print(len(checks), "aggregate rows, 88 completed runs, 23/33 rejected in strict arm")

print(
    "High LR SFT (%):",
    {
        arm: round(agg(groups["sft", "lr_high", arm], "accuracy") * 100, 2)
        for arm in ("llm_governed", "llm_governed_clamp", "rule")
    },
)
print(
    "DDP max parameter difference:",
    {arm: groups["ddp", "noise", arm][0]["final_max_diff"] for arm in ("independent", "wetrain")},
)
