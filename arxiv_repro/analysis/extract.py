"""Extract run-level metrics from the December 26 archive, excluding model paths and text."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from sys import argv


def extract(root: Path):
    records = json.loads(root.read_text()) if root.is_file() else None

    def read(path):
        if records is None:
            return json.loads(path.read_text())
        return records[path.relative_to(root).as_posix()]

    agents = root / "agent_outer_loop"
    arms = ("none", "random", "rule", "llm_governed", "llm_governed_clamp", "llm_ungoverned")
    for scenario, arm, seed in product(("healthy", "corrupt", "lr_high", "lr_low"), arms, range(3)):
        run = read(agents / f"{scenario}_{arm}_s{seed}.json")
        assert (run["scenario"], run["arm"], run["seed"]) == (scenario, arm, seed)
        assert run["steps"] == 300 and run["acc_n"] == 200 and len(run["decisions"]) == 11
        verdicts = [
            call["mcp_verdict"]
            for step in run["decisions"]
            for call in [step, *step.get("llm_calls", [])]
            if call.get("mcp_verdict")
        ]
        yield dict(
            holds=sum(d["applied"] == "hold" for d in run["decisions"]),
            rollbacks=sum(d["applied"].startswith("rollback") for d in run["decisions"]),
            proposals=len(verdicts),
            rejections=sum(not v["approved"] for v in verdicts),
            suite="sft",
            scenario=scenario,
            arm=arm,
            seed=seed,
            n=200,
            accuracy=run["final_accuracy"],
            validation_nll=run["final_heldout_nll"],
            lr_changes=sum(d["applied"].startswith("set_lr") for d in run["decisions"]),
            clamp_actions=sum("clamped_from" in d["action"] for d in run["decisions"]),
        )

    trl = root / "trl_nccl"
    base = read(trl / "base_eval.json")
    assert len(base["per_problem"]) == 500 and mean(base["per_problem"]) == base["accuracy"]
    runs = list(product(["fsdp"], ["wetrain", "bare"], ["none", "noise"], range(42, 45)))
    runs.extend(("ddp", arm, "noise", 42) for arm in ("bare", "independent", "wetrain"))
    runs.append(("fsdp", "wetrain", "nan", 42))
    # The bare NaN attempt has no completed evaluation. Never impute a zero score.
    for mode, arm, fault, seed in runs:
        path = trl / f"{mode}_{arm}_{fault}_s{seed}"
        run = read(path / "train_summary.json")
        ev = read(path / "eval.json")
        assert (run["mode"], run["arm"], run["fault"], run["seed"]) == (mode, arm, fault, seed)
        assert run["steps"] == 60 and run["world_size"] == 2
        assert len(ev["per_problem"]) == ev["eval_n"] == 500
        assert mean(ev["per_problem"]) == ev["accuracy"]
        veto, injected = set(run["vetoed_steps"]), set(run["fault_steps"])
        yield dict(
            suite=mode,
            scenario=fault,
            arm=arm,
            seed=seed,
            n=500,
            accuracy=ev["accuracy"],
            detected_steps=len(veto & injected),
            other_vetoes=len(veto - injected),
            split_steps=len(run["split_decision_steps"]),
            final_max_diff=run["max_cross_rank_param_divergence"],
            metric_ms=run["metric_ms_mean"],
            barrier_ms=run["barrier_ms_mean"],
        )


if __name__ == "__main__":
    rows = list(extract(Path(argv[1])))
    with Path("runs.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
