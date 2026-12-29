"""Cross-task and cross-architecture confirmation on CIFAR-100 with independent validation panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from functools import partial
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torchvision.datasets import CIFAR100
from validate_cifar_control import RATES, load_splits, network, run

from wetrain import AutoResearchLoop, ResearchProposal, ResearchQuestion, confirm_candidate

DISCOVERY = (307, 311)
QUALIFICATION = (313, 317, 331, 337)
TEST = (347, 349, 353, 359, 367, 373, 379, 383, 389, 397)
QUESTION = ResearchQuestion(
    text="Which schedule improves final validation accuracy?", primary_metric="accuracy", direction="max"
)


class ResidualDownsample(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride=2, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        return torch.relu(self.branch(x) + self.skip(x))


def residual():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        ResidualDownsample(32, 64),
        ResidualDownsample(64, 128),
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 384),
        nn.ReLU(),
        nn.Linear(384, 100),
    )


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(value, allow_nan=False) + "\n")
        tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover(train, transferred_trace, previous=None):
    rates = RATES if previous is None else (0.0125, 0.025, *RATES)
    variants = {
        f"{arm}-{lr}": dict(arm=arm, lr=lr, min_steps=9 if arm == "acc_agent" else 0)
        for arm in ("cosine", "acc_agent", "fixed")
        for lr in rates
    }
    variants.update(
        ce_transfer=dict(arm="ce_agent", lr=0.1),
        frozen_transfer=dict(arm="cifar_frozen", lr=0.1, trace=transferred_trace),
    )
    proposals = [
        ResearchProposal.from_variant(proposal_id=name, variant=v, hypothesis="LR changes final top-1 accuracy.")
        for name, v in variants.items()
    ]
    records = {}

    def runner(proposal):
        if previous and proposal.id in previous["records"]:
            assert previous["variants"][proposal.id] == proposal.variant
            group = previous["records"][proposal.id]
        else:
            group = [train(seed=s, **proposal.variant) for s in DISCOVERY]
            records[proposal.id] = group
        return dict(status="completed", metric=mean(r["validation"][-1]["accuracy"] for r in group))

    report = AutoResearchLoop(name="cifar100", question=QUESTION, initial_proposals=proposals, runner=runner).run()
    assert len(report.runs) == len(variants) and all(r.status == "completed" for r in report.runs)

    def winner(arm):
        return max((r for r in report.runs if r.variant["arm"] == arm), key=lambda r: r.metric).proposal_id

    tuned_agent = winner("acc_agent")
    source = records[tuned_agent] if tuned_agent in records else previous["records"][tuned_agent]
    variants["frozen_local"] = dict(arm="cifar_frozen", lr=variants[tuned_agent]["lr"], trace=source[0]["rates"])
    return dict(
        research=report.to_dict(),
        records=records,
        variants=variants,
        winner=report.best_run.proposal_id,
        native=winner("cosine"),
        fixed=winner("fixed"),
        online=tuned_agent,
    )


def qualify(train, dev):

    scores = {}
    records = {}

    def evaluate(name, seed):
        key = f"{name}/{seed}"
        if key not in scores:
            trial = train(seed=seed, evaluation_key="qualification", **dev["variants"][name])
            records[key] = trial
            scores[key] = trial["qualification"]["accuracy"]
        return scores[key]

    def compare(name):
        return confirm_candidate(
            candidate=name,
            baseline=dev["native"],
            direction="max",
            seeds=QUALIFICATION,
            evaluate=evaluate,
            min_wins=3,
            min_improvement=0.001,
        )

    decision = compare(dev["winner"])
    online = compare(dev["online"]) if dev["online"] != dev["winner"] else decision
    return dict(decision=decision, online_check=online, records=records)


def retune(train):
    variants = {f"refined_cosine_{lr}": dict(arm="cosine", lr=lr) for lr in (0.035, 0.05, 0.065, 0.08)}
    variants.update(
        {
            f"early_agent_{lr}_{delay}": dict(arm="acc_agent", lr=lr, min_steps=delay)
            for lr in (0.05, 0.1)
            for delay in (5, 7)
        }
    )
    records = {name: [train(seed=s, **variant) for s in (439, 443)] for name, variant in variants.items()}

    def choose(arm):
        return max(
            (k for k, v in variants.items() if v["arm"] == arm),
            key=lambda k: mean(r["validation"][-1]["accuracy"] for r in records[k]),
        )

    agent, native = choose("acc_agent"), choose("cosine")
    variants["early_frozen"] = dict(arm="cifar_frozen", lr=variants[agent]["lr"], trace=records[agent][0]["rates"])
    return dict(records=records, variants=variants, agent=agent, native=native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("discover", "expand", "qualify", "retune", "test"))
    parser.add_argument("--architecture", choices=("cnn", "residual"), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, default=Path("docs/audits/cifar_control_refine.json"))
    parser.add_argument("--epochs", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    if args.epochs != 16 and args.phase != "test":
        parser.error("Discovery and qualification use 16 epochs")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    factory = partial(network, 100) if args.architecture == "cnn" else residual

    def path(phase):
        suffix = "test32" if phase == "test" and args.epochs == 32 else phase
        return args.output_dir / f"cifar100_{args.architecture}_{suffix}.json"

    transfer = json.loads(args.transfer.read_text())
    if transfer["min_steps"] != 9 or transfer["chosen_lr"]["ce_agent"] != 0.1 or transfer["epochs"] != 16:
        raise ValueError("Expected the original CIFAR-10 refinement protocol")
    header = dict(
        architecture=args.architecture,
        dataset="CIFAR100",
        archive_md5=CIFAR100.tgz_md5,
        parameters=sum(p.numel() for p in factory().parameters()),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        train=40000,
        validation=5000,
        qualification=5000,
        test_size=10000,
        epochs=args.epochs,
        transfer_sha256=digest(args.transfer),
    )
    if args.phase != "discover":
        source_phase = "discover" if args.phase == "expand" else "expand"
        source_path = path(source_phase)
        dev = json.loads(source_path.read_text())
        if dev.get("phase") != source_phase or dev.get("epochs") != 16 or any(
            dev.get(k) != header[k] for k in ("architecture", "archive_md5", "transfer_sha256")
        ):
            raise ValueError(f"Discovery report does not match the requested experiment: {source_path}")
        header["discovery_sha256"] = digest(source_path)
    if args.phase == "retune" and args.architecture != "residual":
        parser.error("The early-decay experiment uses the residual network")
    if args.phase == "test":
        lock = json.loads(path("qualify").read_text())
        if lock.get("phase") != "qualify" or lock.get("discovery_sha256") != header["discovery_sha256"]:
            raise ValueError("Qualification report does not match the expanded search")
        header["qualification_sha256"] = digest(path("qualify"))
        if args.architecture == "residual":
            refined = json.loads(path("retune").read_text())
            if refined.get("phase") != "retune" or refined.get("discovery_sha256") != header["discovery_sha256"]:
                raise ValueError("Residual refinement does not match the expanded search")
            header["refinement_sha256"] = digest(path("retune"))
    train_set, validation_set, confirmation_set, test_set = load_splits(
        args.archive, args.phase == "test", CIFAR100, extra_per_class=50
    )
    assert [len(part[1]) for part in (train_set, validation_set, confirmation_set)] == [40000, 5000, 5000]
    if test_set is not None:
        assert len(test_set[1]) == 10000
    evaluation_set = confirmation_set if args.phase == "qualify" else test_set
    with tempfile.TemporaryDirectory(prefix="wetrain-cifar100-") as temp:
        train = partial(
            run, (train_set, validation_set, evaluation_set), Path(temp), model_factory=factory, epochs=args.epochs
        )
        if args.phase == "discover":
            payload = discover(train, transfer["trace"])
        elif args.phase == "expand":
            payload = discover(train, transfer["trace"], previous=dev)
        elif args.phase == "retune":
            payload = retune(train)
        elif args.phase == "qualify":
            payload = qualify(train, dev)
        else:
            online_lr = dev["variants"][dev["online"]]["lr"]
            names = list(
                dict.fromkeys(
                    [
                        dev["native"],
                        dev["fixed"],
                        dev["winner"],
                        lock["decision"]["selected"],
                        dev["online"],
                        "cosine-0.1",
                        f"cosine-{online_lr}",
                        "acc_agent-0.1",
                        "ce_transfer",
                        "frozen_transfer",
                        "frozen_local",
                    ]
                )
            )
            seeds = TEST
            if args.epochs == 32:
                seeds = (401, 409, 419, 421, 431, 433)
                names = list(
                    dict.fromkeys(
                        [dev["native"], dev["fixed"], dev["online"], lock["decision"]["selected"], "frozen_local"]
                    )
                )
            variants = dict(dev["variants"])
            if args.architecture == "residual":
                variants.update(refined["variants"])
                names += [refined["agent"], refined["native"], "early_frozen"]
            records = {}
            for name in names:
                variant = dict(variants[name])
                if args.epochs == 32:
                    variant["min_steps"] = variant.get("min_steps", 0) * 2
                    if "trace" in variant:
                        variant["trace"] = [rate for rate in variant["trace"] for _ in range(2)]
                records[name] = [train(seed=s, **variant) for s in seeds]
            online = records[dev["online"]][-1]
            replay = train(seed=online["seed"], arm="replay", lr=online["lr"], trace=online["rates"])
            assert all(online[k] == replay[k] for k in ("digest", "rates", "validation", "test", "updates"))
            payload = dict(
                records=records,
                replay=replay,
                selected=lock["decision"]["selected"],
                native=dev["native"],
                fixed=dev["fixed"],
                online=dev["online"],
                winner=dev["winner"],
            )
    write(path(args.phase), dict(**header, phase=args.phase, **payload))


if __name__ == "__main__":
    main()
