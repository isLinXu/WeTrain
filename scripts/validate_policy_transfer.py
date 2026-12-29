"""Prospective selection of frozen and online policies for news and subject-held-out HAR."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import tempfile
from functools import partial
from pathlib import Path
from statistics import mean

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from policy_transfer_data import checksum, har, model, news
from torch import nn

from wetrain import (
    AdaptiveLRAgent,
    AutoResearchLoop,
    Experiment,
    FrozenLRAgent,
    InterventionPolicy,
    ResearchProposal,
    ResearchQuestion,
    confirm_candidate,
)

EPOCHS = 12
SEARCH = (503, 509)
RANK = (521, 523, 541)
QUALIFY = (547, 557, 563, 569)
FINAL = (571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659)
LONG = (661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743)


class DivergedTrial(FloatingPointError):
    def __init__(self, record):
        super().__init__(f"Non-finite validation loss for {record}")
        self.record = record


@torch.no_grad()
def score(net, part, *, per_item=False):
    net.eval()
    x, y = part
    logits = torch.cat([net(batch) for batch in x.split(1024)])
    matches = logits.argmax(1) == y
    stats = dict(accuracy=matches.sum().item() / len(y), ce=nn.functional.cross_entropy(logits, y).item())
    if per_item:
        stats["correct_bits"] = base64.b64encode(np.packbits(matches.cpu().numpy()).tobytes()).decode()
    return stats


def train(
    task,
    parts,
    root,
    *,
    arm,
    lr,
    seed,
    epochs=EPOCHS,
    rates=None,
    panel=None,
    delta=0.025,
    final_validation_only=False,
    model_factory=None,
    evaluation_panels=None,
):
    if final_validation_only and arm != "frozen":
        raise ValueError("Final-only validation is the frozen-policy ablation")
    x, y = parts[0]
    batch = 1024 if task == "news" else 128
    batches = math.ceil(len(y) / batch)
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed + 10000)
    net = (model(task) if model_factory is None else model_factory()).cuda()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=0.0001)
    adapter = scheduler = None
    if arm == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    elif arm == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=epochs * batches, cycle_momentum=False
        )
    elif arm in ("online", "frozen"):
        if arm == "frozen":
            if rates is None or len(rates) != epochs or rates[0] != lr:
                raise ValueError("Frozen trace must match initial rate and training budget")
            agent = FrozenLRAgent(rates)
        else:
            agent = AdaptiveLRAgent(
                metric="accuracy",
                direction="max",
                window=3,
                min_steps=7 * epochs // EPOCHS,
                threshold_mode="rel",
                min_delta=delta,
                min_lr=lr / 16,
            )
        adapter = (
            Experiment(f"{task}-{arm}-{lr}-{delta}-{seed}-{epochs}")
            .artifacts(root)
            .optimizer("sgd", learning_rate=lr)
            .goal(primary_metric="accuracy", direction="max", max_steps=epochs)
            .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=2, min_lr=lr / 16, max_lr=lr))
            .agent(agent)
            .foreign_adapter(optimizer=opt)
        )
    elif arm != "fixed":
        raise ValueError(f"Unknown policy {arm}")
    history, consumed = [], []
    updates = 0
    for epoch in range(epochs):
        current = opt.param_groups[0]["lr"]
        consumed.append(current)
        net.train()
        for idx in torch.randperm(len(y), generator=rng, device="cuda").split(batch):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
            if arm == "onecycle":
                scheduler.step()
            updates += 1
        if final_validation_only and epoch + 1 < epochs:
            val = None
            metrics = {"train_loss": loss.detach().item()}
        else:
            val = score(net, parts[1])
            if not math.isfinite(val["ce"]):
                raise DivergedTrial(
                    dict(
                        status="diverged",
                        task=task,
                        arm=arm,
                        lr=lr,
                        seed=seed,
                        epochs=epochs,
                        delta=delta if arm == "online" else None,
                        failed_epoch=epoch + 1,
                        updates=updates,
                        epoch_first_lr=consumed,
                        validation=history,
                    )
                )
            metrics = {"accuracy": val["accuracy"], "loss": val["ce"]}
        history.append(val)
        if adapter:
            state = adapter.report_step(
                metrics,
                step=epoch + 1,
                learning_rate=current,
                run_agents=epoch + 1 < epochs,
                save_checkpoint=False,
            )
            assert state.should_stop == (epoch + 1 == epochs)
        elif arm == "cosine" and epoch + 1 < epochs:
            scheduler.step()
    calls = None
    if adapter:
        calls = adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0)
        assert calls == sum(a != b for a, b in zip(consumed, consumed[1:], strict=False)) <= 4
        adapter.finish()
    if arm == "frozen":
        assert consumed == list(rates)
    assert updates == epochs * batches
    digest = hashlib.sha256()
    for v in [*net.state_dict().values(), *(opt.state[p]["momentum_buffer"] for p in net.parameters())]:
        digest.update(v.cpu().contiguous().numpy().tobytes())
    record = dict(
        arm=arm,
        lr=lr,
        delta=delta if arm == "online" else None,
        seed=seed,
        epochs=epochs,
        epoch_first_lr=consumed,
        validation=history,
        updates=updates,
        digest=digest.hexdigest(),
        interventions=calls,
    )
    if panel:
        record[panel] = score(net, parts[2] if panel == "qualification" else parts[3], per_item=panel == "test")
    if evaluation_panels:
        record["panels"] = {name: score(net, data) for name, data in evaluation_panels.items()}
    print(task, arm, seed, lr, epochs, round(val["accuracy"], 5), flush=True)
    return record


def search(variants, fit, seeds, name):
    groups = {}

    def runner(p):
        group = []
        for seed in seeds:
            try:
                group.append(fit(seed=seed, **p.variant))
            except DivergedTrial as exc:
                group.append(exc.record)
        groups[p.id] = group
        diverged = [r["seed"] for r in group if r.get("status") == "diverged"]
        if diverged:
            return dict(status="failed", metric=None, metadata={"diverged_seeds": diverged})
        return dict(status="completed", metric=mean(r["validation"][-1]["accuracy"] for r in group))

    proposals = [
        ResearchProposal.from_variant(proposal_id=k, variant=v, hypothesis="LR policy improves final accuracy.")
        for k, v in variants.items()
    ]
    report = AutoResearchLoop(
        name=name,
        question=ResearchQuestion(
            text="Which policy maximizes final validation accuracy?", primary_metric="accuracy", direction="max"
        ),
        initial_proposals=proposals,
        runner=runner,
    ).run()
    failed = {
        r.proposal_id: r.metadata
        for r in report.runs
        if r.status != "completed" and not r.metadata.get("diverged_seeds")
    }
    if failed or len(report.runs) != len(variants):
        raise RuntimeError(f"Incomplete validation trials: {failed}")
    ranked = sorted((r for r in report.runs if r.status == "completed"), key=lambda r: r.metric, reverse=True)
    return groups, [r.proposal_id for r in ranked], report.to_dict()


def discover(fit, previous=None):
    variants = {
        f"{arm}-{lr}": dict(arm=arm, lr=lr)
        for arm in ("fixed", "cosine", "onecycle", "online")
        for lr in (0.01, 0.04, 0.12, 0.32)
    }
    search_seeds, rank_seeds = SEARCH, RANK
    if previous:
        search_seeds, rank_seeds = (751, 757), (761, 769, 773)
        variants = {}
        for arm in ("fixed", "cosine", "onecycle", "online"):
            lr = previous["variants"][arm]["lr"]
            factors = (1.0, 0.5, 2.0) if arm == "online" else (1.0, 0.5, 0.75, 1.5, 2.0)
            for factor in factors:
                variants[f"{arm}-{factor}"] = dict(arm=arm, lr=lr * factor)
            if arm == "online":
                for delta in (0.0025, 0.0075):
                    variants[f"online-delta-{delta}"] = dict(arm=arm, lr=lr, delta=delta)
    groups, order, report = search(variants, fit, search_seeds, "lr-search")
    finalists = {
        arm: variants[next(k for k in order if variants[k]["arm"] == arm)]
        for arm in ("fixed", "cosine", "onecycle", "online")
    }
    origin = next(k for k in order if variants[k]["arm"] == "online")
    finalists["frozen"] = dict(arm="frozen", lr=finalists["online"]["lr"], rates=groups[origin][0]["epoch_first_lr"])
    ranked, ids, shortlist = search(finalists, fit, rank_seeds, "policy-shortlist")
    return dict(
        search=report,
        search_records=groups,
        shortlist=shortlist,
        rank_records=ranked,
        order=ids,
        variants=finalists,
        native=next(k for k in ids if k in ("onecycle", "cosine")),
        source=dict(id=origin, seed=search_seeds[0]),
    )


def qualify(fit, dev, seeds=QUALIFY):
    records = {}

    def evaluate(arm, seed):
        key = f"{arm}/{seed}"
        if key not in records:
            records[key] = fit(seed=seed, **dev["variants"][arm], panel="qualification")
        return records[key]["qualification"]["accuracy"]

    def compare(arm):
        return confirm_candidate(
            candidate=arm,
            baseline=dev["native"],
            direction="max",
            seeds=seeds,
            evaluate=evaluate,
            min_wins=3,
            min_improvement=0.001,
        )

    # The same independent panel also audits the frozen candidate if search chose another policy.
    winner = compare(dev["order"][0])
    no_frozen = compare(next(k for k in dev["order"] if k != "frozen"))
    frozen_check = compare("frozen")
    return dict(decision=winner, without_frozen=no_frozen, frozen_check=frozen_check, records=records)


def crossed(a, b, units):
    seeds = [r["seed"] for r in a]
    assert seeds == [r["seed"] for r in b]

    def matrix(group):
        return np.array(
            [
                np.unpackbits(np.frombuffer(base64.b64decode(r["test"]["correct_bits"]), dtype=np.uint8))[: len(units)]
                for r in group
            ],
            dtype=np.int8,
        )

    correct_a, correct_b = matrix(a), matrix(b)
    for bits, rs in ((correct_a, a), (correct_b, b)):
        assert np.allclose(bits.mean(axis=1), [r["test"]["accuracy"] for r in rs], rtol=0, atol=1e-12)
    differences = correct_a - correct_b
    _, ids = np.unique(units, return_inverse=True)
    counts = np.bincount(ids)
    sums = np.array([np.bincount(ids, weights=row) for row in differences])
    rng = np.random.default_rng(20261120)
    draws = []
    for _ in range(2000):
        ss = rng.integers(len(seeds), size=len(seeds))
        uu = rng.integers(len(counts), size=len(counts))
        draws.append(100 * sums[ss].mean(axis=0)[uu].sum() / counts[uu].sum())
    delta = 100 * differences.mean(axis=1)
    return dict(
        mean_pp=float(delta.mean()),
        interval_pp=np.quantile(draws, [0.025, 0.975]).tolist(),
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        seeds=seeds,
        clusters=len(counts),
        draws=len(draws),
    )


def confirm(fit, dev, lock, units, epochs, original):
    seeds = FINAL if epochs == EPOCHS else LONG
    records = {}
    variants = dict(dev["variants"])
    old_name = next((k for k, v in variants.items() if v == original), "original")
    variants[old_name] = original
    for name, variant in variants.items():
        config = dict(variant)
        if config["arm"] == "frozen":
            config["rates"] = [r for r in config["rates"] for _ in range(epochs // EPOCHS)]
        records[name] = [fit(seed=s, epochs=epochs, panel="test", **config) for s in seeds]
    source = records["online"][-1]
    replay = fit(
        arm="frozen", lr=source["lr"], seed=source["seed"], rates=source["epoch_first_lr"], epochs=epochs, panel="test"
    )
    assert all(
        source[k] == replay[k] for k in ("epoch_first_lr", "validation", "test", "updates", "digest", "interventions")
    )
    selected = lock["decision"]["selected"]
    native = dev["native"]
    pairs = [
        (selected, "fixed"),
        (selected, old_name),
        (selected, native),
        ("online", native),
        ("frozen", native),
        ("online", "frozen"),
        (selected, lock["without_frozen"]["selected"]),
    ]
    return dict(
        selected=selected,
        native=native,
        original=old_name,
        without_frozen=lock["without_frozen"]["selected"],
        records=records,
        replay=replay,
        unit_ids=units.tolist(),
        comparisons={f"{a}/{b}": crossed(records[a], records[b], units) for a, b in dict.fromkeys(pairs)},
    )


def reuse(fit, refined, path, validation_size):
    reproduced = []
    for phase, epochs in (("test", EPOCHS), ("test24", 2 * EPOCHS)):
        baseline = json.loads(path(phase).read_text())
        if baseline["refinement_sha256"] != checksum(path("refine"), "sha256"):
            raise ValueError("Frozen reference and refinement disagree")
        variant = dict(refined["variants"]["frozen"])
        variant["rates"] = [lr for lr in variant["rates"] for _ in range(epochs // EPOCHS)]
        for ref in baseline["records"]["frozen"][:3]:
            trial = fit(seed=ref["seed"], epochs=epochs, panel="test", final_validation_only=True, **variant)
            if (
                any(trial[k] != ref[k] for k in ("epoch_first_lr", "digest", "test", "updates", "interventions"))
                or trial["validation"][-1] != ref["validation"][-1]
                or any(v is not None for v in trial["validation"][:-1])
            ):
                raise RuntimeError("Final-only validation failed to reproduce the dense frozen-policy run")
            reproduced.append(trial)
    return dict(
        records=reproduced,
        reference_sha256={s: checksum(path(s), "sha256") for s in ("test", "test24")},
        avoided_validation_examples=sum((r["epochs"] - 1) * validation_size for r in reproduced),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("discover", "qualify", "refine", "requalify", "test", "test24", "reuse"))
    p.add_argument("--task", choices=("news", "har", "har-swapped"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    testing = args.phase in ("test", "test24", "reuse")
    if args.task == "news":
        parts, units, meta = news(args.data, testing)
    else:
        parts, units, meta = har(args.data, testing, swap_panels=args.task == "har-swapped")

    def path(phase):
        return args.out / f"transfer_{args.task}_{phase}.json"

    header = dict(
        task=args.task,
        phase=args.phase,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        sizes=[len(v[1]) if v is not None else None for v in parts],
        data=meta,
        parameters=sum(p.numel() for p in model(args.task).parameters()),
    )
    if args.phase != "discover":
        dev = json.loads(path("discover").read_text())
        assert dev["task"] == args.task and dev["phase"] == "discover" and dev["sizes"][:3] == header["sizes"][:3]
        for key, value in dev["data"].items():
            if key != "test_removed" and meta.get(key) != value:
                raise ValueError(f"Data provenance changed for {key}")
        header["discovery_sha256"] = checksum(path("discover"), "sha256")
    if args.phase == "requalify" or testing:
        refined = json.loads(path("refine").read_text())
        header["refinement_sha256"] = checksum(path("refine"), "sha256")
        if refined["discovery_sha256"] != header["discovery_sha256"]:
            raise ValueError("Refinement used another discovery report")
    if testing:
        old = json.loads(path("qualify").read_text())
        lock = json.loads(path("requalify").read_text())
        if (
            old["discovery_sha256"] != header["discovery_sha256"]
            or lock["refinement_sha256"] != header["refinement_sha256"]
        ):
            raise ValueError("Qualification report does not match discovery")
        header["original_qualification_sha256"] = checksum(path("qualify"), "sha256")
        header["qualification_sha256"] = checksum(path("requalify"), "sha256")
        original = dev["variants"][old["decision"]["selected"]]
    with tempfile.TemporaryDirectory() as tmp:
        fit = partial(train, args.task, parts, Path(tmp))
        if args.phase == "discover":
            payload = discover(fit)
        elif args.phase == "refine":
            payload = discover(fit, previous=dev)
        elif args.phase == "requalify":
            payload = qualify(fit, refined, seeds=(787, 797, 809, 811))
        elif args.phase == "qualify":
            payload = qualify(fit, dev)
        elif args.phase == "reuse":
            payload = reuse(fit, refined, path, len(parts[1][1]))
        else:
            payload = confirm(fit, refined, lock, units, EPOCHS if args.phase == "test" else 2 * EPOCHS, original)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        artifact = Path(tmp) / "result.json"
        artifact.write_text(json.dumps(dict(**header, **payload), allow_nan=False) + "\n")
        artifact.replace(path(args.phase))


if __name__ == "__main__":
    main()
