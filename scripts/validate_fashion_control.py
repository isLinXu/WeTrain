"""Fashion-MNIST GPU comparison. Select settings on validation before confirmation."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torchvision.datasets import MNIST, FashionMNIST

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy

EPOCHS = 16
BATCH = 512
LRS = (0.03, 0.1)
DEV_SEEDS = (17, 31)
FINAL_SEEDS = (151, 157, 163, 167, 173)
NATIVE = ("fixed", "cosine", "plateau")


def load_part(root, train, device, dataset):
    prefix = "train-" if train else "t10k-"
    tensors = []
    resources = FashionMNIST.resources if dataset == "fashion" else MNIST.resources
    for name, checksum in resources:
        if not name.startswith(prefix):
            continue
        content = (root / name).read_bytes()
        if hashlib.md5(content).hexdigest() != checksum:
            raise ValueError(f"{dataset} checksum mismatch: {name}")
        is_image = "images" in name
        raw = np.frombuffer(gzip.decompress(content), dtype=np.uint8, offset=16 if is_image else 8).copy()
        values = torch.from_numpy(raw).to(device)
        tensors.append(values.view(-1, 1, 28, 28).float().div_(255) if is_image else values.long())
    return tuple(tensors)


def split_data(root, confirm, device, dataset):
    x, y = load_part(root, True, device, dataset)
    rng = torch.Generator().manual_seed(20261119)
    train, valid = [], []
    for label in range(10):
        indices = torch.where(y.cpu() == label)[0]
        assert len(indices) > 600
        perm = indices[torch.randperm(len(indices), generator=rng)]
        valid.append(perm[:600])
        train.append(perm[600:])
    train_idx, val_idx = torch.cat(train), torch.cat(valid)
    assert len(train_idx) == 54000 and len(val_idx) == 6000
    return (
        (x[train_idx], y[train_idx]),
        (x[val_idx], y[val_idx]),
        load_part(root, False, device, dataset) if confirm else None,
    )


def network():
    return nn.Sequential(
        nn.Conv2d(1, 24, 5, stride=2, padding=2),
        nn.BatchNorm2d(24),
        nn.ReLU(),
        nn.Conv2d(24, 48, 3, stride=2, padding=1),
        nn.BatchNorm2d(48),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(48 * 7 * 7, 96),
        nn.ReLU(),
        nn.Linear(96, 10),
    )


@torch.no_grad()
def score(model, part):
    model.eval()
    x, y = part
    logits = torch.cat([model(batch) for batch in x.split(BATCH)])
    return {
        "ce": nn.functional.cross_entropy(logits, y).item(),
        "accuracy": (logits.argmax(1) == y).float().mean().item(),
    }


def run(data, root, arm, lr, seed, replay=None, *, delta=1e-4, metric_scale=1.0):
    (x, y), valid, test = data
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 10000)
    model = network().to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0001)
    adapter = scheduler = None
    if arm == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    if arm in ("plateau", "plateau_rel"):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            factor=0.5,
            patience=2,
            cooldown=1,
            threshold=delta,
            threshold_mode="rel" if arm == "plateau_rel" else "abs",
            min_lr=lr / 16,
        )
    if arm in ("agent", "tuned_abs", "relative"):
        exp = (
            Experiment(f"fashion-{arm}-{lr}-{delta}-{seed}-{metric_scale}")
            .artifacts(root)
            .optimizer("sgd", learning_rate=lr)
            .goal(primary_metric="loss", max_steps=EPOCHS)
            .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=2, min_lr=lr / 16, max_lr=lr))
        )
        exp.agent(
            AdaptiveLRAgent(
                window=3,
                patience=2,
                min_lr=lr / 16,
                min_delta=delta,
                threshold_mode="rel" if arm == "relative" else "abs",
            )
        )
        adapter = exp.foreign_adapter(optimizer=opt)
    rates, history = [], []
    updates = 0
    started = time.monotonic()
    for epoch in range(EPOCHS):
        if replay is not None:
            opt.param_groups[0]["lr"] = replay[epoch]
        rate = opt.param_groups[0]["lr"]
        rates.append(rate)
        model.train()
        for idx in torch.randperm(len(x), generator=rng).to(x.device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            updates += 1
        val = score(model, valid)
        history.append(val)
        if adapter is not None:
            result = adapter.report_step(
                {"loss": val["ce"] * metric_scale},
                step=epoch + 1,
                learning_rate=rate,
                run_agents=epoch + 1 < EPOCHS,
                save_checkpoint=False,
            )
            assert result.should_stop == (epoch + 1 == EPOCHS)
        elif scheduler is not None and epoch + 1 < EPOCHS:
            if arm in ("plateau", "plateau_rel"):
                scheduler.step(val["ce"])
            else:
                scheduler.step()
    if adapter is not None:
        calls = adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0)
        assert calls == sum(a != b for a, b in zip(rates[:-1], rates[1:], strict=True))
        adapter.finish()
    assert updates == EPOCHS * ((len(x) + BATCH - 1) // BATCH)
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.cpu().contiguous().numpy().tobytes())
    for param in model.parameters():
        digest.update(opt.state[param]["momentum_buffer"].cpu().contiguous().numpy().tobytes())
    record = dict(
        arm=arm,
        delta=delta,
        lr=lr,
        seed=seed,
        rates=rates,
        validation=history,
        updates=updates,
        digest=digest.hexdigest(),
        training_seconds=time.monotonic() - started,
    )
    if test is not None:
        record["test"] = score(model, test)
    print(arm, lr, seed, round(val["ce"], 5), round(record["training_seconds"], 1), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "refine", "confirm", "ablate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--development", type=Path, help="Input JSON from the preceding development phase.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("fashion", "mnist"), default="fashion")
    args = parser.parse_args()
    if args.phase != "develop" and args.development is None:
        parser.error("--development is required for refinement and confirmation")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    confirm = args.phase in ("confirm", "ablate")
    data = split_data(args.data, confirm, device, args.dataset)
    records = []
    report = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        phase=args.phase,
        dataset=args.dataset,
        epochs=EPOCHS,
        batch=BATCH,
        records=records,
    )
    with tempfile.TemporaryDirectory(prefix="wetrain-fashion-") as tmp:
        root = Path(tmp)
        if args.phase == "develop":
            chosen = {}
            scores = {}
            for arm in (*NATIVE, "agent"):
                candidates = {}
                for lr in LRS:
                    group = [run(data, root, arm, lr, seed) for seed in DEV_SEEDS]
                    candidates[lr] = statistics.mean(r["validation"][-1]["ce"] for r in group)
                    records.extend(group)
                chosen[arm] = min(candidates, key=candidates.get)
                scores[arm] = candidates[chosen[arm]]
            report.update(chosen=chosen, scores=scores, reference=min(NATIVE, key=scores.get))
        elif args.phase == "refine":
            development = json.loads(args.development.read_text())
            chosen = {arm: [lr, 1e-4] for arm, lr in development["chosen"].items()}
            scores = development["scores"].copy()
            # Equal candidate counts for each refined family. Reuse deterministic
            # cosine runs when the same configurations were evaluated earlier.
            grids = {
                "relative": [(lr, d) for lr in LRS for d in (0.025, 0.075, 0.15)],
                "tuned_abs": [(lr, d) for lr in LRS for d in (0.0075, 0.0225, 0.045)],
                "plateau_rel": [(lr, d) for lr in LRS for d in (0.025, 0.075, 0.15)],
                "cosine": [(lr, 1e-4) for lr in (0.01, 0.02, 0.03, 0.05, 0.075, 0.1)],
            }
            for arm, grid in grids.items():
                candidates = {}
                for lr, delta in grid:
                    group = [r for r in development["records"] if r["arm"] == arm and r["lr"] == lr]
                    if not group:
                        group = [run(data, root, arm, lr, seed, delta=delta) for seed in DEV_SEEDS]
                    records.extend(group)
                    candidates[lr, delta] = statistics.mean(r["validation"][-1]["ce"] for r in group)
                chosen[arm] = min(candidates, key=candidates.get)
                scores[arm] = candidates[chosen[arm]]
            reference = min((*NATIVE, "plateau_rel"), key=scores.get)
            report.update(chosen=chosen, scores=scores, reference=reference)
        elif args.phase == "ablate":
            development = json.loads(args.development.read_text())
            reference = development["reference"]
            lr, delta = development["chosen"]["relative"]
            frozen = next(
                r["rates"]
                for r in development["records"]
                if r["arm"] == "relative" and r["lr"] == lr and r["delta"] == delta and r["seed"] == DEV_SEEDS[0]
            )
            report.update(reference=reference, frozen_source_seed=DEV_SEEDS[0], lr=lr)
            for seed in FINAL_SEEDS:
                records.append(run(data, root, reference, lr, seed, delta=development["chosen"][reference][1]))
                records.append(run(data, root, "agent", lr, seed))
                records.append(run(data, root, "frozen", lr, seed, frozen))
        else:
            development = json.loads(args.development.read_text())
            chosen, reference = development["chosen"], development["reference"]
            report.update(chosen=chosen, reference=reference)
            for seed in FINAL_SEEDS:
                for arm in (reference, "agent", "tuned_abs", "relative"):
                    lr, delta = chosen[arm]
                    records.append(run(data, root, arm, lr, seed, delta=delta))
            agent = records[-1]
            replay = run(data, root, "replay", agent["lr"], agent["seed"], agent["rates"])
            for key in ("digest", "rates", "validation", "test", "updates"):
                assert replay[key] == agent[key]
            report["replay_digest"] = replay["digest"]
            # Change only the units reported to the controller. Compare trajectories
            # with the same seed, same optimizer, and identical training inputs.
            report["scale_checks"] = {}
            for arm in ("tuned_abs", "relative"):
                original = next(r for r in records if r["arm"] == arm and r["seed"] == FINAL_SEEDS[-1])
                scaled = run(
                    data, root, arm, original["lr"], original["seed"], delta=original["delta"], metric_scale=100.0
                )
                same = all(scaled[key] == original[key] for key in ("digest", "rates", "validation", "test", "updates"))
                if arm == "relative":
                    assert same
                report["scale_checks"][arm] = dict(scale=100.0, identical=same, record=scaled)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
