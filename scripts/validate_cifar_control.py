"""Paired CIFAR-10 control experiments using a real PyTorch optimizer and validation feedback."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import statistics
import tarfile
import tempfile
from functools import partial
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10, CIFAR100
from validate_fashion_control import score

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy

EPOCHS = 16
BATCH = 512
DEV = (19, 41)
CONFIRM = (181, 191, 193, 197, 199, 211, 223, 227)
RATES = (0.05, 0.1, 0.2)
# Relative LR at each epoch in the published Fashion-MNIST development trace.
TRANSFER = (1,) * 4 + (0.5,) * 2 + (0.25,) * 2 + (0.125,) * 2 + (0.0625,) * 6


def load_splits(archive, confirm, dataset=CIFAR10, *, extra_per_class=0):
    classes = 100 if dataset is CIFAR100 else 10
    per_class = 50000 // classes
    validation_count = per_class // 10
    if not 0 <= extra_per_class < per_class - validation_count:
        raise ValueError("Invalid confirmation validation size")
    with archive.open("rb") as f:
        digest = hashlib.md5()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != dataset.tgz_md5:
            raise ValueError("Archive does not match torchvision's official CIFAR checksum")
    with tarfile.open(archive, "r:gz") as tar:

        def part(files):
            arrays, labels = [], []
            for name, md5 in files:
                buf = tar.extractfile(f"{dataset.base_folder}/{name}").read()
                if hashlib.md5(buf).hexdigest() != md5:
                    raise ValueError(f"Unexpected CIFAR member checksum for {name}")
                batch = pickle.loads(buf, encoding="bytes")
                arrays.append(batch[b"data"])
                labels.extend(batch[b"fine_labels" if dataset is CIFAR100 else b"labels"])
            x = torch.from_numpy(np.concatenate(arrays)).view(-1, 3, 32, 32).cuda().float()
            return x.div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last), torch.tensor(
                labels, device="cuda"
            )

        x, y = part(dataset.train_list)
        rng = torch.Generator().manual_seed(20261119)
        train, valid, extra = [], [], []
        for label in range(classes):
            indices = torch.where(y.cpu() == label)[0]
            assert len(indices) == per_class
            shuffled = indices[torch.randperm(len(indices), generator=rng)]
            boundary = validation_count + extra_per_class
            train.append(shuffled[boundary:])
            valid.append(shuffled[:validation_count])
            extra.append(shuffled[validation_count:boundary])
        i, j = torch.cat(train), torch.cat(valid)
        k = torch.cat(extra)
        test = part(dataset.test_list) if confirm else None
        return (x[i], y[i]), (x[j], y[j]), (x[k], y[k]) if extra_per_class else None, test


def load(archive, confirm):
    train, valid, _, test = load_splits(archive, confirm)
    return train, valid, test


def network(classes=10):
    layers = []
    channels = 3
    for width in (32, 64, 96):
        layers.extend(
            [nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        )
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(96 * 4 * 4, 192), nn.ReLU(), nn.Linear(192, classes))


def run(data, root, arm, seed, lr, *, min_steps=0, trace=None, epochs=EPOCHS, model_factory=network, evaluation_key="test"):
    if arm not in {"cosine", "plateau", "ce_agent", "acc_agent", "fixed", "fashion_frozen", "cifar_frozen", "replay"}:
        raise ValueError(f"Unknown control arm {arm!r}")
    if (trace is not None) != (arm in {"fashion_frozen", "cifar_frozen", "replay"}):
        raise ValueError("Only frozen schedules and replay take a rate trace")
    (x, y), valid, test = data
    if trace is not None and len(trace) != epochs:
        raise ValueError("Expected one frozen rate per training epoch")
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed + 10000)
    model = model_factory().to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0001)
    adapter = scheduler = None
    if arm == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    elif arm == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=2, cooldown=1, min_lr=lr / 16
        )
    elif arm in ("ce_agent", "acc_agent"):
        monitor_ce = arm == "ce_agent"
        agent = AdaptiveLRAgent(
            metric="loss" if monitor_ce else "accuracy",
            direction="min" if monitor_ce else "max",
            min_delta=0.15 if monitor_ce else 0.025,
            threshold_mode="rel",
            window=3,
            patience=2,
            min_lr=lr / 16,
            min_steps=min_steps,
        )
        adapter = (
            Experiment(f"cifar-{arm}-{seed}-{lr}-{min_steps}")
            .artifacts(root)
            .optimizer("sgd", learning_rate=lr)
            .goal(primary_metric="accuracy", direction="max", max_steps=epochs)
            .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=2, min_lr=lr / 16, max_lr=lr))
            .agent(agent)
            .foreign_adapter(optimizer=opt)
        )
    rates, history = [], []
    updates = 0
    for epoch in range(epochs):
        if trace is not None:
            opt.param_groups[0]["lr"] = trace[epoch]
        rate = opt.param_groups[0]["lr"]
        rates.append(rate)
        model.train()
        for idx in torch.randperm(len(x), generator=rng, device=x.device).split(BATCH):
            batch = x[idx]
            flip = torch.rand((len(idx), 1, 1, 1), generator=rng, device=x.device) < 0.5
            images = torch.where(flip, batch.flip((3,)), batch)
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(images), y[idx]).backward()
            opt.step()
            updates += 1
        val = score(model, valid)
        history.append(val)
        if adapter is not None:
            result = adapter.report_step(
                {"loss": val["ce"], "accuracy": val["accuracy"]},
                step=epoch + 1,
                learning_rate=rate,
                run_agents=epoch + 1 < epochs,
                save_checkpoint=False,
            )
            assert result.should_stop == (epoch + 1 == epochs)
        elif scheduler is not None and epoch + 1 < epochs:
            if arm == "plateau":
                scheduler.step(val["accuracy"])
            else:
                scheduler.step()
    calls = None
    if adapter is not None:
        calls = adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0)
        assert calls == sum(a != b for a, b in zip(rates, rates[1:], strict=False)) <= 4
        adapter.finish()
    assert updates == epochs * ((len(x) + BATCH - 1) // BATCH)
    digest = hashlib.sha256()
    for value in [*model.state_dict().values(), *(opt.state[p]["momentum_buffer"] for p in model.parameters())]:
        digest.update(value.cpu().contiguous().numpy().tobytes())
    record = dict(
        arm=arm,
        seed=seed,
        lr=lr,
        min_steps=min_steps,
        rates=rates,
        validation=history,
        updates=updates,
        digest=digest.hexdigest(),
        interventions=calls,
    )
    if test is not None:
        record[evaluation_key] = score(model, test)
    print(arm, seed, lr, min_steps, val, flush=True)
    return record


def ranking(records):
    return (
        statistics.mean(r["validation"][-1]["accuracy"] for r in records),
        -statistics.mean(r["validation"][-1]["ce"] for r in records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "refine", "confirm"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--epochs", type=int, choices=(16, 32), default=EPOCHS)
    args = parser.parse_args()
    if args.epochs != EPOCHS and args.phase != "confirm":
        parser.error("Development uses 16 epochs")
    if args.phase != "develop" and args.previous is None:
        parser.error("--previous is required")
    prev = json.loads(args.previous.read_text()) if args.previous is not None else {}
    required_phase = {"refine": "develop", "confirm": "refine"}.get(args.phase)
    if required_phase and prev.get("phase") != required_phase:
        parser.error(f"Expected a {required_phase} report")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data = load(args.archive, args.phase == "confirm")
    records = []
    report = dict(
        phase=args.phase,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        batch=BATCH,
        epochs=args.epochs,
        archive_md5=CIFAR10.tgz_md5,
        parameters=sum(p.numel() for p in network().parameters()),
        records=records,
    )
    if args.previous:
        report["previous_sha256"] = hashlib.sha256(args.previous.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="wetrain-cifar-") as directory:
        train = partial(run, data, Path(directory), epochs=args.epochs)
        if args.phase == "develop":
            chosen = {}
            for arm in ("cosine", "plateau", "ce_agent", "fashion_frozen"):
                groups = {}
                for lr in RATES:
                    trace = [lr * f for f in TRANSFER] if arm == "fashion_frozen" else None
                    group = [train(arm, s, lr, trace=trace) for s in DEV]
                    records.extend(group)
                    groups[lr] = ranking(group)
                chosen[arm] = max(groups, key=groups.get)
            report["chosen_lr"] = chosen
            report["native"] = max(
                ("cosine", "plateau"),
                key=lambda arm: ranking([r for r in records if r["arm"] == arm and r["lr"] == chosen[arm]]),
            )
        elif args.phase == "refine":
            # Match the three-candidate native search. Transfer the CE agent's selected LR.
            lr = prev["chosen_lr"]["ce_agent"]
            groups = {}
            for delay in (0, 6, 9):
                groups[delay] = [train("acc_agent", s, lr, min_steps=delay) for s in DEV]
                records.extend(groups[delay])
            delay = max(groups, key=lambda d: ranking(groups[d]))
            report.update(
                chosen_lr=prev["chosen_lr"],
                native=prev["native"],
                min_steps=delay,
                frozen_source_seed=DEV[0],
                trace=groups[delay][0]["rates"],
            )
        else:
            chosen, native, delay = prev["chosen_lr"], prev["native"], prev["min_steps"]
            repeats = args.epochs // EPOCHS
            delay *= repeats
            frozen_trace = [lr for lr in prev["trace"] for _ in range(repeats)]
            report.update(chosen_lr=chosen, native=native, min_steps=delay, trace=frozen_trace)
            for seed in CONFIRM:
                for arm in (native, "fashion_frozen", "ce_agent", "acc_agent", "cifar_frozen"):
                    lr = chosen.get(arm, chosen["ce_agent"])
                    trace = frozen_trace if arm == "cifar_frozen" else None
                    if arm == "fashion_frozen":
                        trace = [lr * f for f in TRANSFER for _ in range(repeats)]
                    records.append(train(arm, seed, lr, min_steps=delay if arm == "acc_agent" else 0, trace=trace))
                if delay:
                    unguarded = train("acc_agent", seed, chosen["ce_agent"])
                    unguarded["arm"] = "acc_agent_no_delay"
                    records.append(unguarded)
            source = next(r for r in records if r["seed"] == CONFIRM[-1] and r["arm"] == "acc_agent")
            replay = train("replay", source["seed"], source["lr"], trace=source["rates"])
            for key in ("digest", "validation", "test", "updates", "rates"):
                assert source[key] == replay[key], key
            report["replay"] = replay
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
