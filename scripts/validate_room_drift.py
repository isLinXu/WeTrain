"""Repeat chronological promotion on UCI room occupancy, reserving both January dates."""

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
from torch import nn
from validate_gas_drift import BUDGETS, CONFIRM, FINAL, compare, develop, fits
from validate_policy_transfer import train

from wetrain import confirm_candidate

ARCHIVE = "a0db79ee96ea297c22458ac77a28fba20d41246e75d24b2655ca3ab624cc08fd"
TEST_DATES = ("2018/01/10", "2018/01/11")
DECEMBER = {"2017/12/22", "2017/12/23", "2017/12/24", "2017/12/25", "2017/12/26"}


def data(path, testing):
    if checksum(path, "sha256") != ARCHIVE:
        raise ValueError("Unexpected UCI room archive")
    groups = defaultdict(list)
    with zipfile.ZipFile(path) as z, z.open("Occupancy_Estimation.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f))
        features = [k for k in reader.fieldnames if k not in {"Date", "Time", "Room_Occupancy_Count"}]
        for r in reader:
            date = r["Date"]
            if date not in DECEMBER and date not in TEST_DATES:
                raise ValueError(f"Unexpected date {date}")
            if date in TEST_DATES and not testing:
                continue
            groups[date].append((r["Time"], [float(r[k]) for k in features], int(r["Room_Occupancy_Count"])))
    rows = defaultdict(list)
    dropped = 0
    for date, samples in sorted(groups.items()):
        samples.sort(key=lambda r: r[0])
        for i, (time, x, y) in enumerate(samples):
            if date in ("2017/12/22", "2017/12/23"):
                h, m, _ = map(int, time.split(":"))
                if h % 6 == 3:
                    group = "monitor"
                elif (h % 6 == 2 and m >= 55) or (h % 6 == 4 and m < 5):
                    dropped += 1
                    continue
                else:
                    group = "fit"
            elif date in TEST_DATES:
                group = str(7 + 2 * TEST_DATES.index(date) + int(i >= len(samples) // 2))
            else:
                group = {"2017/12/24": "4", "2017/12/25": "5", "2017/12/26": "6"}[date]
            rows[group].append((x, y))
    center = np.array([x for x, _ in rows["fit"]], dtype=np.float32).mean(0)
    scale = np.array([x for x, _ in rows["fit"]], dtype=np.float32).std(0).clip(1e-6)
    panels, counts = {}, {}
    for group, values in rows.items():
        x, y = zip(*values, strict=True)
        xt = ((np.array(x, dtype=np.float32) - center) / scale).clip(-8, 8)
        panels[group] = torch.from_numpy(xt).cuda(), torch.tensor(y, device="cuda")
        counts[group] = dict(sorted(Counter(y).items()))
    if testing:
        xt, yt = (torch.cat([panels[str(i)][j] for i in range(7, 11)]) for j in range(2))
        for cl in yt.unique().tolist():
            panels[f"class-{cl}"] = xt[yt == cl], yt[yt == cl]
    parts = panels.pop("fit"), panels.pop("monitor")
    meta = dict(
        features=features,
        counts=counts,
        discarded_gap=dropped,
        fit_sha256=hashlib.sha256(
            parts[0][0].cpu().numpy().tobytes() + parts[0][1].cpu().numpy().tobytes()
        ).hexdigest(),
    )
    return parts, panels, meta


def model(name):
    if name == "linear":
        return nn.Linear(16, 4)
    return nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 4))


def floor_choice(decision):
    incumbent = decision["choices"]["incumbent"]
    reports = {}
    records = decision["confirmation"]
    for k, report in decision["panel_decisions"].items():

        def evaluate(policy, seed):
            return mean(r["accuracy"] for r in records[policy][seed - CONFIRM[0]]["panels"].values())

        equal = confirm_candidate(
            candidate=k,
            baseline=incumbent,
            direction="max",
            seeds=CONFIRM,
            evaluate=evaluate,
            min_wins=4,
            min_improvement=0.001,
        )
        worst = min(r["mean_gain"] or 0.0 for r in report["panels"].values())
        reports[k] = dict(equal=equal, worst=worst, eligible=equal["selected"] == k and worst >= -0.001)
    choice = max((k for k in reports if reports[k]["eligible"]), key=lambda k: reports[k]["equal"]["mean_gain"] or 0.0)
    return choice, reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("lock", "test"))
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    testing = args.phase == "test"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock_path = args.out / "room_drift_lock.json"
    lock = json.loads(lock_path.read_text()) if testing else None
    parts, panels, meta = data(args.data, testing)
    sources = {
        f: checksum(Path(__file__).parent / f, "sha256")
        for f in (
            "validate_room_drift.py",
            "validate_gas_drift.py",
            "validate_policy_transfer.py",
            "../src/wetrain/research/confirmation.py",
        )
    }
    if testing and (lock["sources"] != sources or lock["data"]["fit_sha256"] != meta["fit_sha256"]):
        raise ValueError("Locked source or training data changed")
    result = dict(
        data=meta,
        sources=sources,
        archive_sha256=ARCHIVE,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        conditions={},
    )
    if testing:
        result["lock_sha256"] = checksum(lock_path, "sha256")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("linear", "mlp"):
            for epochs in BUDGETS:
                key = f"{name}-{epochs}"
                fit = partial(train, "room", parts, Path(tmp), epochs=epochs, model_factory=partial(model, name))
                if testing:
                    decision = lock["conditions"][key]
                    records = fits(
                        fit,
                        decision["candidates"],
                        FINAL,
                        {p: v for p, v in panels.items() if p not in ("4", "5", "6")},
                    )
                    if any("panels" not in r for runs in records.values() for r in runs):
                        raise ValueError("Locked room candidate diverged")
                    choices = decision["choices"]
                    report = compare(records, choices)
                    pairs = compare(records, {**choices, "panel": choices["floor"], "pooled": choices["panel"]})[
                        "differences"
                    ]
                    report["differences"].update(
                        {
                            k: v
                            for k, v in (
                                ("floor/panel", pairs["panel/pooled"]),
                                ("floor/incumbent", pairs["panel/incumbent"]),
                            )
                        }
                    )
                    entry = dict(records=records, **report)
                else:
                    entry = develop(fit, panels)
                    choice, audit = floor_choice(entry)
                    entry["choices"]["floor"] = choice
                    entry["floor_decisions"] = audit
                result["conditions"][key] = entry
    runs = [
        r
        for c in result["conditions"].values()
        for k in (("records",) if testing else ("search", "confirmation"))
        for group in c[k].values()
        for r in group
    ]
    result.update(
        attempts=len(runs),
        updates=sum(r["updates"] for r in runs),
        outcomes=dict(Counter(r.get("status", "completed") for r in runs)),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out = Path(tmp) / "result.json"
        out.write_text(json.dumps(result, allow_nan=False) + "\n")
        out.replace(args.out / f"room_drift_{args.phase}.json")


if __name__ == "__main__":
    main()
