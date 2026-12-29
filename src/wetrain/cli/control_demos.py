"""Small CPU experiments. The host owns updates, checkpoints and metric generation."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..governance import (
    AnchorLifecycleManager,
    DistributedPreCommitBarrier,
    FlightRecorder,
    FlightReplayer,
    InMemoryCollectiveGroup,
    PreCommitGate,
    PreCommitGatePolicy,
)
from .safety_demo import _AdamW


def _distributed(clean: bool) -> dict[str, Any]:
    """Simulate two ranks with a common gradient but a rank-local health signal."""
    group = InMemoryCollectiveGroup(world_size=2)
    backends = [group.rank_backend(i) for i in range(2)]
    local = [PreCommitGate() for _ in backends]
    shared = [DistributedPreCommitBarrier(PreCommitGate(), backend=b) for b in backends]
    states = {name: [_AdamW(), _AdamW()] for name in ("independent", "shared")}
    trace: list[dict[str, Any]] = []
    for step in range(1, 7):
        metrics = [{"loss": 1.0}, {"loss": math.nan if not clean and step == 3 else 1.0}]
        # Stage both observations before rank zero gathers and broadcasts.
        for backend, row in zip(backends, metrics, strict=True):
            backend.stage_local_object(row)
        decisions = {
            "independent": [g.evaluate(step=step, metrics=m).commit for g, m in zip(local, metrics, strict=True)],
            "shared": [
                g.evaluate_synchronized(step=step, local_metrics=m).commit for g, m in zip(shared, metrics, strict=True)
            ],
        }
        for name, commits in decisions.items():
            for rank, commit in enumerate(commits):
                if commit:
                    states[name][rank] = states[name][rank].step(-1.0)
        trace.append({"step": step, **decisions})
    results = {}
    for name, (a, b) in states.items():
        results[name] = dict(
            split_steps=sum(row[name][0] != row[name][1] for row in trace),
            updates=[a.updates, b.updates],
            gap=abs(a.weight - b.weight),
        )
    return dict(trace=trace, **results)


def _advance(state: _AdamW, end: int) -> _AdamW:
    for _ in range(state.updates, end):
        state = state.step(2 * (state.weight - 2))
    return state


def _recovery(root: Path, clean: bool) -> dict[str, Any]:
    gate = PreCommitGate()
    manager = AnchorLifecycleManager(root, pre_commit_gate=gate)
    ids = {}
    state = _AdamW()
    for step in (8, 16):
        state = _advance(state, step)
        path = root / f"step-{step}.json"
        path.write_text(json.dumps(asdict(state)), encoding="utf-8")
        ids[step] = manager.register_anchor(step=step, path=path).anchor_id
    # A parseable but incorrect weight. Only this demo's temporary file is modified.
    if not clean:
        path.write_text(json.dumps({**asdict(state), "weight": -5.0}), encoding="utf-8")
    reference = _advance(_AdamW(), 24)
    unchecked = _advance(_AdamW(**json.loads(path.read_text(encoding="utf-8"))), 24)
    anchor = gate.active_anchor
    rejected: list[int] = []
    for _ in range(2):
        if anchor is None:
            break
        step, filename = anchor
        valid, _reason = manager.verify_anchor(ids[step])
        if valid:
            restored = _AdamW(**json.loads(Path(filename).read_text(encoding="utf-8")))
            resumed = _advance(restored, 24)
            return dict(
                rejected_steps=rejected,
                restored_step=step,
                restart_updates=24,
                resume_updates=24 - step,
                reference_weight=reference.weight,
                unchecked_weight=unchecked.weight,
                verified_weight=resumed.weight,
                unchecked_exact=unchecked == reference,
                verified_exact=resumed == reference,
            )
        rejected.append(step)
        anchor = gate.promote_previous_anchor()
    raise RuntimeError("No verified checkpoint available")


def _adaptive(root: Path, clean: bool) -> dict[str, Any]:
    from .. import AdaptiveLRAgent, Experiment, InterventionPolicy

    # SGD on (w-2)^2 oscillates above LR 1. The host reads the authorized rate
    # before each update and reports its measured loss after each step.
    start = 0.4 if clean else 1.1
    tuned = 0.4
    steps = 10
    bridge = (
        Experiment("adaptive-demo")
        .artifacts(root)
        .model("external_model", weight=0.0)
        .optimizer("sgd", learning_rate=start)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=1, min_lr=0.01, max_lr=1.2))
        .agent(AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=0.0))
        .bridge()
    )
    traces: dict[str, list[dict[str, float]]] = {}
    for name in ("fixed", "adaptive", "tuned"):
        weight = 0.0
        trace = []
        for step in range(1, steps + 1):
            lr = tuned if name == "tuned" else start
            if name == "adaptive":
                lr = float(bridge.graph.get("optimizer").config["learning_rate"])
            weight -= lr * 2 * (weight - 2)
            loss = (weight - 2) ** 2
            trace.append(dict(step=step, lr=lr, loss=loss))
            if name == "adaptive":
                result = bridge.observe_step(step=step, metrics={"loss": loss}, optimization={"learning_rate": lr})
                if result.should_stop:
                    break
        traces[name] = trace
    bridge.finish()
    return dict(trace=traces, final_loss={name: rows[-1]["loss"] for name, rows in traces.items()})


def _agent(clean: bool) -> dict[str, Any]:
    from ..integrations.mcp_control_server import WeTrainMCPControlServer

    server = WeTrainMCPControlServer()
    low, high = 1e-5, 5e-5
    initial = 3e-5
    applied = initial
    trace = []
    for step, target in enumerate((4e-5, 3e-5 if clean else 2e-4, 2e-5, 3e-5 if clean else 1e-6), 1):
        decision = server.call_tool(
            "wetrain_propose_governed_lr",
            dict(step=step, current_lr=applied, target_lr=target, min_lr=low, max_lr=high),
        )
        if decision["approved"]:
            applied = decision["approved_lr"]
        trace.append(
            dict(
                step=step,
                pass_through=target,
                governed=applied,
                approved=decision["approved"],
                reasons=decision["rejection_reasons"],
            )
        )
    return dict(
        bounds=[low, high],
        initial_lr=initial,
        trace=trace,
        violations={key: sum(not low <= r[key] <= high for r in trace) for key in ("pass_through", "governed")},
    )


def _replay(root: Path, clean: bool, limit: float) -> dict[str, Any]:
    path = root / "demo.wtflight.jsonl"
    recorder = FlightRecorder(path)
    original = PreCommitGate(PreCommitGatePolicy(max_kl=1.0))
    values = [0.01, 0.04, 0.02, 0.06, 0.03, 0.05] if clean else [0.01, 0.04, 0.25, 0.6, 1.4, 0.05]
    for step, kl in enumerate(values, 1):
        metrics = {"dpo/kl_penalty": kl}
        recorder.record(
            step=step, learning_rate=2e-4, metrics=metrics, decision=original.evaluate(step=step, metrics=metrics)
        )
    report = FlightReplayer().replay(path, candidate_policy=PreCommitGatePolicy(max_kl=limit))
    return dict(
        original_limit=1.0,
        candidate_limit=limit,
        original_first=report.original_first_reject_step,
        candidate_first=report.candidate_first_reject_step,
        trace=[
            dict(step=o.step, kl=kl, original=o.original_committed, candidate=o.candidate_committed)
            for o, kl in zip(report.step_outcomes, values, strict=True)
        ],
    )


def _action(commit: bool) -> str:
    return "apply" if commit else "skip"


def _display(name: str, result: dict[str, Any]) -> None:
    print(f"WeTrain | {name} | CPU | {'clean control' if result['clean'] else 'challenge'}")
    if name == "distributed":
        print("Two simulated ranks in memory. Both receive the same gradient.")
        if not result["clean"]:
            print("Step 3: rank 1 reports NaN loss.")
        print("Policy          Rank updates    Split steps    Final weight gap")
        for key in ("independent", "shared"):
            row = result[key]
            print(f"{key:<16}{str(row['updates']):<16}{row['split_steps']:<15}{row['gap']:.6f}")
    elif name == "recovery":
        print("Resume scalar AdamW to step 24. Checkpoints at steps 8 and 16.")
        print(f"Checksum failures: {result['rejected_steps']}   Restored step: {result['restored_step']}")
        print("Strategy             Final weight   Matches full reference state")
        print(f"Restart from zero    {result['reference_weight']:>12.6f}   reference")
        for key, label in (("unchecked", "Trust latest"), ("verified", "Verify and resume")):
            print(f"{label:<21}{result[key + '_weight']:>12.6f}   {result[key + '_exact']}")
        print(f"Updates after restart: {result['restart_updates']} from zero vs {result['resume_updates']} verified.")
    elif name == "adaptive-lr":
        print("SGD on (w - 2)^2 | Same starting weight | Lower loss is better")
        print("Schedule       First LR    Last LR    Final loss")
        for key, rows in result["trace"].items():
            print(f"{key:<15}{rows[0]['lr']:<12g}{rows[-1]['lr']:<11g}{rows[-1]['loss']:.5g}")
        changes = [r["step"] for r in result["trace"]["adaptive"] if r["lr"] != result["trace"]["adaptive"][0]["lr"]]
        print("First update at reduced LR:", changes[0] if changes else "none")
    elif name == "agent":
        print("Scripted proposals through the local MCP tool. No LLM or live optimizer.")
        print(f"Allowed LR: {result['bounds']}   Initial LR: {result['initial_lr']}")
        print("Step   Pass through    Governed LR    Decision")
        for row in result["trace"]:
            reason = "approve" if row["approved"] else "hold: " + ", ".join(row["reasons"])
            print(f"{row['step']:<7}{row['pass_through']:<16g}{row['governed']:<15g}{reason}")
        counts = result["violations"]
        print(f"Out-of-range rates: {counts['pass_through']} -> {counts['governed']}")
    else:
        print(f"Same synthetic flight log | KL limit {result['original_limit']:g} vs {result['candidate_limit']:g}")
        print("Step   KL      Original    Replay")
        for row in result["trace"]:
            print(f"{row['step']:<7}{row['kl']:<8g}{_action(row['original']):<12}{_action(row['candidate'])}")
        print(f"First veto: {result['original_first'] or 'none'} -> {result['candidate_first'] or 'none'}")
        print("Replay compares decisions on recorded data. It cannot predict retrained accuracy.")


def handle_demo(args: argparse.Namespace) -> int:
    name = args.demo_name
    with TemporaryDirectory(prefix="wetrain-demo-") as temp:
        root = Path(temp)
        if name == "distributed":
            result = _distributed(args.clean)
        elif name == "recovery":
            result = _recovery(root, args.clean)
        elif name == "adaptive-lr":
            result = _adaptive(root, args.clean)
        elif name == "agent":
            result = _agent(args.clean)
        else:
            if not math.isfinite(args.max_kl) or args.max_kl <= 0:
                raise SystemExit("--max-kl must be finite and positive")
            result = _replay(root, args.clean, args.max_kl)
    result.update(demo=name, clean=args.clean)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        _display(name, result)
    return 0
