"""Recompute archived metrics offline or exercise the current checkout on CPU."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ARCHIVE = BASE / "archive"
ANALYSIS = BASE / "analysis"
AUDITS = BASE / "audit_scripts"
OUTPUT = ROOT / "artifacts" / "report"


def check_inputs():
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if hashlib.sha256((BASE / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive mismatch: {rel}")


def compare(actual, expected, key="paired"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{key}: unexpected keys")
        for name, value in expected.items():
            compare(actual[name], value, f"{key}/{name}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{key}/{i}")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-9):
            raise ValueError(f"{key}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"{key}: {actual} != {expected}")


def run(out, *args):
    paths = [ROOT / "src", ROOT, ROOT / "scripts", ROOT / "examples/pytrio_icvl"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    env.setdefault("OMP_NUM_THREADS", "1")
    print("Running", *args, flush=True)
    log = out / ("doctor.json" if args[0] == "-m" else Path(str(args[0])).stem + ".log")
    with log.open("w") as stream:
        res = subprocess.run([sys.executable, *args], cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if res.returncode:
        raise RuntimeError(f"See {log}\n{log.read_text(errors='replace')[-1800:]}")


def compare_monitor(reference, rerun):
    # Timing depends on hardware and workload. Do not require identical latency.
    for name in (
        "healthy_step_fpr_pct",
        "collapse_warn_detection_rate_pct",
        "collapse_crit_detection_rate_pct",
        "mean_first_warn_step",
        "mean_first_crit_step",
        "mean_lead_time_before_step10",
        "auroc_by_step",
    ):
        compare(rerun[name], reference[name], name)


def verify(out, figures):
    check_inputs()
    contracts = json.loads((ARCHIVE / "adapter_contracts.json").read_text())
    if len(contracts) != 19 or not all(c["passed"] and c["achieved_level"] == "L4" for c in contracts.values()):
        raise ValueError("Expected 19 passing L4 contracts")
    timing = json.loads((ARCHIVE / "control_plane_5000_cpu.json").read_text())
    compare(timing["steps"], 5000, "CPU steps")
    loop = timing["components"]["end_to_end_control_plane"]
    manuscript = (BASE / "paper/main.tex").read_text()
    for key in ("mean_ms", "p50_ms", "p95_ms"):
        if str(loop[key]) not in manuscript:
            raise ValueError(f"CPU benchmark mismatch: {key}")
    print("PASS: archived adapter contracts and 5,000-step CPU repeat")
    monitor = json.loads((ARCHIVE / "results_p1_icvl_and_collapse.json").read_text())["smollm2_collapse_auroc"]
    repeat = json.loads((ARCHIVE / "smollm2_mps_rerun.json").read_text())
    compare_monitor(monitor, repeat)
    print("PASS: archived SmolLM2 repeat, 16 AUROCs and six detection metrics")
    run(out, ANALYSIS / "extract.py", ARCHIVE / "observations.json")
    if (out / "runs.csv").read_text() != (ARCHIVE / "runs.csv").read_text():
        raise ValueError("Extracted SFT or TRL results differ from runs.csv")
    for name in ("schedulers.json", "gloo.json"):
        shutil.copyfile(ARCHIVE / name, out / name)
    run(out, ANALYSIS / "paired.py")
    paired = json.loads((out / "paired.json").read_text())
    compare(paired, json.loads((ARCHIVE / "paired.json").read_text()))
    run(out, ANALYSIS / "tables.py", BASE / "paper/main.tex")
    run(out, ANALYSIS / "checks.py")
    if figures:
        run(out, ANALYSIS / "figures.py")
    print((out / "tables.log").read_text().strip())
    print((out / "checks.log").read_text().strip())
    for k in ("4B", "35B", "long"):
        row = paired[k]["contrasts"]["wetrain_no_surprisal-grpo"]
        print(f"{k} Curriculum - GRPO: {row['pp']:+.2f} pp, item p={row['exact']:.6f}")
    print("PASS: archived results (44 evaluation files, 64 paired items per study)")


def cpu(out):
    run(out, "-m", "wetrain.governance.control_cli", "doctor", "--format", "json")
    doctor = json.loads((out / "doctor.json").read_text())
    if not doctor["all_certified_l4"] or len(doctor["certifications"]) != 19:
        raise RuntimeError("Adapter certification failed")
    compare(doctor["certifications"], json.loads((ARCHIVE / "adapter_contracts.json").read_text()), "contracts")
    run(out, AUDITS / "mcp_agent_in_loop_eval.py")
    mcp = json.loads((out / "results_mcp_agent_eval.json").read_text())
    compare([mcp["episodes_total"], mcp["valid_recovery_approved"], mcp["unsafe_blocked_or_clamped"]], [100, 25, 75])
    run(out, BASE / "cloud_runs/train_icvl_ablation.py", "--smoke-test")
    run(out, ANALYSIS / "gloo.py")
    gloo = json.loads((out / "gloo.json").read_text())
    compare([gloo["steps"], gloo["vetoes"]], [1008, 756])
    run(out, AUDITS / "p1_real_fault_suite.py")
    faults = json.loads((out / "results_p1_real_fault_suite.json").read_text())
    f1 = faults["real_f1"]["moment_hijack"]["summary"]
    print("F1a accuracy (%):", {k: round(v["eval_acc"]["mean"] * 100, 2) for k, v in f1.items()})
    if f1["wetrain_pre_commit"]["eval_acc"]["mean"] <= f1["post_rollback"]["eval_acc"]["mean"]:
        raise ValueError("F1a ordering differs from report")
    for mode in ("nan_input", "inf_overflow"):
        f = faults["real_f3"][mode]
        compare([f["trials"], f["wetrain_intercept_rate"], f["wetrain_full_state_sha256_exact_rate"]], [5, 1, 1])
    for mode in ("batch_spike", "nan_grad"):
        f = faults["real_f4"][mode]
        compare(
            [
                f["trials"],
                f["cluster_reject_consensus_rate"],
                f["cross_rank_full_state_sha256_parity_rate"],
                f["healthy_fpr"],
            ],
            [5, 1, 1, 0],
        )
    print("PASS: 19 contracts, 100 MCP cases, local ICVL, 1008 Gloo decisions and F3/F4 invariants")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["verify", "cpu", "figures", "p2", "schedulers", "critic", "synthetic"],
        nargs="?",
        default="verify",
    )
    parser.add_argument("--rerun-smol", action="store_true", help="Train SmolLM2 from cached files in schedulers mode")
    args = parser.parse_args()
    if args.rerun_smol and args.mode != "schedulers":
        parser.error("--rerun-smol requires schedulers")
    out = OUTPUT / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("verify", "figures"):
        verify(out, args.mode == "figures")
    elif args.mode == "cpu":
        cpu(out)
    elif args.mode in ("critic", "synthetic"):
        flags = ["--synthetic-only"] if args.mode == "synthetic" else []
        run(out, AUDITS / "p1_calibrated_icvl_and_collapse_auroc.py", *flags)
        run(out, AUDITS / "p1_icvl_golden_zone_active.py")
    elif args.mode == "p2":
        run(out, AUDITS / "p2_skip_step_overhead_and_bss.py")
    else:
        extra = ["--rerun-smol"] if args.rerun_smol else []
        run(out, AUDITS / "p1_strong_schedulers_and_fpr.py", *extra)
    print("Output:", out)


if __name__ == "__main__":
    main()
