"""Switch off LR interventions at the locked online policy's initial rate."""

import argparse
import json
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
import validate_gas_drift as gas
import validate_room_drift as room
from policy_transfer_data import checksum
from validate_policy_transfer import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["gas", "room"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    protocol = gas if args.task == "gas" else room
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts, panels, meta = protocol.data(args.data, True)
    path = args.out / f"{args.task}_drift_test.json"
    test = json.loads(path.read_bytes())
    lock_path = args.out / f"{args.task}_drift_lock.json"
    lock = json.loads(lock_path.read_bytes())
    assert test["lock_sha256"] == checksum(lock_path, "sha256") and test["data"] == json.loads(json.dumps(meta))
    for source, sha in test["sources"].items():
        assert checksum(Path(__file__).parent / source, "sha256") == sha
    result = dict(
        lock_sha256=test["lock_sha256"],
        test_sha256=checksum(path, "sha256"),
        script_sha256=checksum(Path(__file__), "sha256"),
        conditions={},
    )
    rng = np.random.default_rng(9001)
    boot = rng.integers(len(gas.FINAL), size=(5000, len(gas.FINAL)))
    count = updates = 0
    with tempfile.TemporaryDirectory() as tmp:
        for key, condition in lock["conditions"].items():
            name, epochs = key.split("-")
            online_key = condition["choices"]["online"]
            arm, lr = condition["candidates"][online_key]
            assert arm == "online"
            reference = test["conditions"][key]["records"]
            fixed_key = f"fixed-{lr}"
            added = []
            if fixed_key in reference:
                fixed = reference[fixed_key]
            else:
                fit = partial(
                    train, args.task, parts, Path(tmp), epochs=int(epochs), model_factory=partial(protocol.model, name)
                )
                added = gas.fits(
                    fit,
                    {fixed_key: ("fixed", lr)},
                    gas.FINAL,
                    {k: v for k, v in panels.items() if k not in ("4", "5", "6")},
                )[fixed_key]
                if any("panels" not in r for r in added):
                    raise ValueError(f"Matched-rate control diverged for {key}")
                fixed = added
                count += len(added)
                updates += sum(r["updates"] for r in added)
            online = reference[online_key]
            diffs = []
            for a, b in zip(online, fixed, strict=True):
                assert a["seed"] == b["seed"] and a["updates"] == b["updates"] and a["lr"] == b["lr"] == lr
                if a["interventions"] == 0:
                    assert a["digest"] == b["digest"]
                diffs.append(
                    [100 * (a["panels"][p]["accuracy"] - b["panels"][p]["accuracy"]) for p in ("7", "8", "9", "10")]
                )
            differences = np.array(diffs)
            avg = differences.mean(1)
            result["conditions"][key] = dict(
                online=online_key,
                fixed=fixed_key,
                added=added,
                seeds=list(gas.FINAL),
                by_period_pp=differences.mean(0).tolist(),
                mean_pp=float(avg.mean()),
                interval_pp=np.quantile(avg[boot].mean(1), [0.025, 0.975]).tolist(),
                wins=int((avg > 0).sum()),
                ties=int((avg == 0).sum()),
                interventions=[r["interventions"] for r in online],
            )
    result.update(attempts=count, updates=updates)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "result.json"
        out.write_text(json.dumps(result, allow_nan=False) + "\n")
        out.replace(args.out / f"{args.task}_drift_ablation.json")


if __name__ == "__main__":
    main()
