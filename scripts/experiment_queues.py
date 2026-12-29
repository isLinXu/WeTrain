"""Print the experiment matrix. Only --execute starts training or API calls."""

import argparse
import itertools
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SCENARIOS = ("lr_high", "corrupt", "lr_low", "healthy")
ARMS = ("none", "rule", "random", "llm_governed", "llm_ungoverned")
TRL = "scripts/verify_trl_grpo_nccl_precommit.py"


def trl_jobs(out, model):
    for seed in (42, 43, 44):
        modes = [("fsdp", arm, fault) for fault in ("none", "noise") for arm in ("bare", "wetrain")]
        if seed == 42:
            modes.extend(("fsdp", arm, "nan") for arm in ("bare", "wetrain"))
            modes.extend(("ddp", arm, "noise") for arm in ("bare", "independent", "wetrain"))
        for mode, arm, fault in modes:
            tag = f"{mode}_{arm}_{fault}_s{seed}"
            folder = out / tag
            train = [
                PY,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                TRL,
                "--model",
                model,
                "--mode",
                mode,
                "--arm",
                arm,
                "--fault",
                fault,
                "--fault-steps",
                "15,30,45",
                "--steps",
                "60",
                "--seed",
                str(seed),
                "--out-dir",
                str(folder),
            ]
            yield tag, [train, evaluation(str(folder / "model"), folder / "eval.json")]


def evaluation(model, dest):
    return [PY, TRL, "--eval-only", "--eval-model", model, "--eval-out", str(dest)]


def sft_jobs(out, model, clamp):
    arms = ("llm_governed_clamp",) if clamp else ARMS
    for seed, scenario, arm in itertools.product(range(3), SCENARIOS, arms):
        tag = f"{scenario}_{arm}_s{seed}"
        yield (
            tag,
            [
                [
                    PY,
                    "scripts/agent_outer_loop_benchmark.py",
                    "--model",
                    model,
                    "--arm",
                    arm,
                    "--scenario",
                    scenario,
                    "--seed",
                    str(seed),
                    "--steps",
                    "300",
                    "--decision-interval",
                    "25",
                    "--out",
                    str(out / (tag + ".json")),
                ]
            ],
        )


def cloud_jobs(out):
    for seed in (42, 43, 44):
        tag = "qwen35_4b_seed" + ("42_v3" if seed == 42 else str(seed))
        yield (
            tag,
            [
                [
                    PY,
                    "examples/pytrio_icvl/train_icvl_qwen4_35b.py",
                    "--actor-model",
                    "Qwen/Qwen3.5-4B",
                    "--critic-model",
                    "Qwen/Qwen3.5-4B",
                    "--dataset",
                    "math500",
                    "--train-problems",
                    "64",
                    "--eval-problems",
                    "64",
                    "--eval-offset",
                    "320",
                    "--eval-k",
                    "2",
                    "--lora-rank",
                    "8",
                    "--batch-size",
                    "4",
                    "--group-size",
                    "6",
                    "--max-refs",
                    "3",
                    "--max-tokens",
                    "1024",
                    "--actor-steps",
                    "8",
                    "--actor-lr",
                    "4e-5",
                    "--filter-hard-pool",
                    "--screen-group-size",
                    "4",
                    "--mid-eval-every",
                    "4",
                    "--seed",
                    str(seed),
                    "--arms",
                    "grpo,dapo_dynamic,wetrain_no_surprisal,wetrain_icvl_hybrid",
                    "--save-eval-dir",
                    str(out / tag),
                    "--swanlab-mode",
                    "disabled",
                ]
            ],
        )


@contextmanager
def controller(out, env):
    model = os.environ.get("AGENT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    url = "http://127.0.0.1:8001/v1/models"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 8001))
    with (out / "controller.log").open("w") as stream:
        with subprocess.Popen(
            [PY, "scripts/hf_openai_server.py", "--model", model, "--served-name", "qwen7b", "--port", "8001"],
            cwd=ROOT,
            env={**env, "CUDA_VISIBLE_DEVICES": "1"},
            stdout=stream,
            stderr=subprocess.STDOUT,
        ) as proc:
            try:
                for _ in range(150):
                    time.sleep(2)
                    if proc.poll() is not None:
                        raise RuntimeError("Controller exited. Check controller.log")
                    try:
                        with urllib.request.urlopen(url, timeout=2) as response:
                            if b"qwen7b" in response.read():
                                break
                    except OSError:
                        continue
                else:
                    raise TimeoutError("Controller unavailable. Check controller.log")
                yield
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["trl", "sft", "clamp", "4b"])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/report/training")
    args = parser.parse_args()
    model = os.environ.get("SFT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    agent = args.suite in ("sft", "clamp")
    out = args.output.resolve() / ("agent_outer_loop" if agent else "trl_nccl" if args.suite == "trl" else "cloud_runs")
    if agent:
        jobs = list(sft_jobs(out, model, args.suite == "clamp"))
    elif args.suite == "trl":
        jobs = list(trl_jobs(out, model))
    else:
        jobs = list(cloud_jobs(out))
    print(f"{len(jobs)} training attempts in {out}")
    if not args.execute:
        for tag, steps in jobs:
            for step in steps:
                print(tag, shlex.join(step))
        return
    if any(out.is_relative_to(ROOT / folder) for folder in ("src", "scripts", "examples", "docs")):
        parser.error("Choose an output directory outside the source and documentation directories")
    out.mkdir(parents=True, exist_ok=True)
    # Never mix incomplete output with a fresh queue.
    (out / (args.suite + ".started")).touch(exist_ok=False)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [ROOT / "src", ROOT])))
    failures = []
    if args.suite == "trl":
        jobs.insert(0, ("base", [evaluation(model, out / "base_eval.json")]))
    with controller(out, env) if agent else nullcontext():
        for tag, steps in jobs:
            print(tag, flush=True)
            for i, command in enumerate(steps):
                log = out / f"{tag}.{i}.log"
                with log.open("w") as stream:
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    print(f"FAILED {tag}: see {log}", file=sys.stderr)
                    failures.append(tag)
                    if tag != "fsdp_bare_nan_s42":
                        raise SystemExit(result.returncode)
                    break
    if args.suite == "4b":
        subprocess.run([PY, ROOT / "scripts/analyze_paired_scores.py", out, "--4b-only"], cwd=out, check=True)
    if failures:
        raise SystemExit(f"Incomplete runs: {failures}. No scores imputed.")


if __name__ == "__main__":
    main()
