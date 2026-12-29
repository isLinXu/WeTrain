"""Compare guarded LR adaptation with matched native HF training on Flickr8k captions."""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

import pyarrow.parquet as pq
import torch
import torch.nn.functional as functional
from PIL import Image
from verify_vlm_milestone import (
    AutoProcessor,
    Experiment,
    InterventionPolicy,
    LoraConfig,
    SmolVLMForConditionalGeneration,
    Trace,
    Trainer,
    TrainingArguments,
    build_hf_trainer_callback,
    get_peft_model,
    set_seed,
)

from wetrain import AdaptiveLRAgent

LR = 2e-4
STEPS = 256
TRAIN = 1024
TEST = 256
SEEDS = (2027, 2029)


def split(paths, train_size=TRAIN, test_size=TEST, holdout_excluded=()):
    unique = {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                raw = row["image"]["bytes"]
                key = hashlib.sha256(raw).hexdigest()
                caption = row.get("captions") or row.get("caption") or row.get("text")
                if isinstance(caption, list):
                    caption = caption[0]
                if not isinstance(caption, str) or not caption.strip():
                    raise ValueError(f"Invalid caption in {path}: {list(row)}")
                unique.setdefault(key, (raw, caption.strip()))
    keys = sorted(unique)
    if len(keys) < train_size + test_size:
        raise ValueError(f"Only {len(keys)} unique images")
    random.Random(6109).shuffle(keys)
    if not holdout_excluded:
        return {k: unique[k] for k in keys[:train_size]}, {
            k: unique[k] for k in keys[train_size : train_size + test_size]
        }
    excluded = set(holdout_excluded)
    holdout = [k for k in keys if k not in excluded][:test_size]
    if len(holdout) != test_size:
        raise ValueError(f"Only {len(holdout)} images eligible for the new holdout")
    reserved = set(holdout)
    training = [k for k in keys if k not in reserved][:train_size]
    return {k: unique[k] for k in training}, {k: unique[k] for k in holdout}


def prepare(processor, rows):
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}],
            }
        ],
        add_generation_prompt=True,
    )
    result = []
    for raw, caption in rows.values():
        with Image.open(io.BytesIO(raw)) as im:
            image = im.convert("RGB").resize((256, 256))
        row = dict(processor(text=prompt, images=[image], return_tensors="pt"))
        prefix = row["input_ids"]
        answer = processor.tokenizer(
            caption, add_special_tokens=False, truncation=True, max_length=64, return_tensors="pt"
        ).input_ids
        row["input_ids"] = torch.cat((prefix, answer), 1)
        row["attention_mask"] = torch.ones_like(row["input_ids"])
        row["labels"] = torch.cat((torch.full_like(prefix, -100), answer), 1)
        row["pixel_values"] = row["pixel_values"].bfloat16()
        result.append(row)
    return result


def collate(rows):
    lengths = [row["input_ids"].shape[-1] for row in rows]
    padded = max(lengths)
    fills = {"input_ids": 0, "attention_mask": 0, "labels": -100}
    result = {}
    for key in rows[0]:
        if key in fills:
            items = [
                functional.pad(row[key], (0, padded - size), value=fills[key])
                for row, size in zip(rows, lengths, strict=True)
            ]
        else:
            items = [row[key] for row in rows]
        result[key] = torch.cat(items)
    return result


@torch.inference_mode()
def evaluate(model, rows, batch_size):
    model.eval()
    device = next(model.parameters()).device
    pairs = []
    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        inputs = {k: v.to(device) for k, v in collate(rows[start:end]).items()}
        labels = inputs.pop("labels")[:, 1:].contiguous()
        shifted = [rows[(i + len(rows) // 2) % len(rows)] for i in range(start, end)]
        wrong = {**inputs, "pixel_values": torch.cat([row["pixel_values"] for row in shifted]).to(device)}
        batch_losses = []
        for item in (inputs, wrong):
            logits = model(**item).logits[:, :-1].float()
            losses = functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
            scores = losses.sum(1) / labels.ne(-100).sum(1)
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite test loss")
            batch_losses.append(scores.tolist())
        pairs.extend([list(pair) for pair in zip(*batch_losses, strict=True)])
    return dict(
        loss=mean(x[0] for x in pairs),
        shuffled_loss=mean(x[1] for x in pairs),
        grounding_rate=mean(a < b for a, b in pairs),
        pairs=pairs,
    )


def run(path, root, mode, seed, train, test, *, batch_size, accumulation, steps):
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = SmolVLMForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*text_model.*\.(q_proj|v_proj)", task_type="CAUSAL_LM")
    )
    if mode == "pretrained":
        return dict(**evaluate(model.cuda(), test, batch_size))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=LR / 8)
        if mode == "cosine"
        else torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lambda _: 1.0)
    )
    trace = Trace()
    callbacks = [trace]
    callback = None
    if mode in ("observe", "adaptive", "gentle"):
        experiment = (
            Experiment("flickr-caption")
            .artifacts(root / "wetrain")
            .optimizer("adamw", learning_rate=LR)
            .goal(primary_metric="loss", direction="min", max_steps=steps)
        )
        if mode in ("adaptive", "gentle"):
            experiment.interventions(
                InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=48, min_lr=LR / 8, max_lr=LR)
            )
            experiment.agent(
                AdaptiveLRAgent(
                    window=3,
                    min_steps=steps // 2 if mode == "gentle" else 64,
                    reduce_factor=0.8 if mode == "gentle" else 0.5,
                    min_delta=0.02,
                    threshold_mode="rel",
                    min_lr=LR / 8,
                )
            )
        callback = build_hf_trainer_callback(experiment.bridge(), apply_learning_rate=mode != "observe")
        callbacks.append(callback)
    args = TrainingArguments(
        output_dir=str(root / "native"),
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulation,
        logging_steps=16,
        save_strategy="no",
        remove_unused_columns=False,
        bf16=True,
        seed=seed,
        report_to=[],
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train,
        data_collator=collate,
        callbacks=callbacks,
        optimizers=(optimizer, scheduler),
    )
    started = perf_counter()
    fit = trainer.train()
    training_wall_seconds = perf_counter() - started
    assert trainer.state.global_step == len(trace.rates) == steps
    digest = hashlib.sha256()
    for parameter in model.parameters():
        if parameter.requires_grad:
            digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    count = callback.adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0) if callback else None
    if mode in ("adaptive", "gentle"):
        assert count == sum(a != b for a, b in zip(trace.rates, trace.rates[1:], strict=False))
    return dict(
        **evaluate(model, test, batch_size),
        updates=steps,
        lr=trace.rates,
        digest=digest.hexdigest(),
        interventions=count,
        loss_history=[entry for entry in trainer.state.log_history if "loss" in entry],
        training_seconds=fit.metrics["train_runtime"],
        training_wall_seconds=training_wall_seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-size", type=int, default=TRAIN)
    parser.add_argument("--test-size", type=int, default=TEST)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs=2, default=SEEDS)
    parser.add_argument("--gentle", action="store_true")
    parser.add_argument("--holdout-exclude-audit", type=Path, action="append", default=[])
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    effective_batch = args.batch_size * args.accumulation
    if (
        min(args.batch_size, args.accumulation) < 1
        or args.train_size < effective_batch
        or args.train_size % effective_batch
        or args.test_size < 2
        or len(set(args.seeds)) != 2
    ):
        parser.error(
            "Use positive batch sizes, a train size divisible by the effective batch, a holdout of at least two images and distinct seeds"
        )
    steps = args.train_size // effective_batch
    args.out.mkdir(parents=True, exist_ok=False)
    excluded = set()
    previous = {}
    for source in args.holdout_exclude_audit:
        raw = source.read_bytes()
        earlier = json.loads(raw)
        excluded.update(earlier["train_image_sha256"])
        excluded.update(earlier["test_image_sha256"])
        previous[source.name] = hashlib.sha256(raw).hexdigest()
    train, test = split(args.shards, args.train_size, args.test_size, excluded)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = {"longest_edge": 256}
    processor.image_processor.max_image_size = {"longest_edge": 256}
    processor.image_processor.do_image_splitting = False
    processor.image_seq_len = 16  # (256 / patch size 16 / scale factor 4) ** 2
    train_rows, test_rows = prepare(processor, train), prepare(processor, test)
    audit = dict(
        model=Path(args.model).name,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.shards},
        train_image_sha256=list(train),
        test_image_sha256=list(test),
        runs={},
        holdout_exclusion_audits=previous,
        gentle=args.gentle,
        protocol=dict(batch_size=args.batch_size, accumulation=args.accumulation, steps=steps, seeds=list(args.seeds)),
    )
    def save_audit():
        pending = args.out / "audit.pending.json"
        pending.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        pending.replace(args.out / "audit.json")

    for seed in args.seeds:
        modes = (
            ("pretrained", "fixed", "observe", "cosine", "adaptive")
            if seed == args.seeds[0]
            else ("fixed", "cosine", "adaptive")
        )
        if args.gentle:
            modes += ("gentle",)
        for mode in modes:
            key = f"{seed}-{mode}"
            print(f"Starting {key}", flush=True)
            audit["runs"][key] = run(
                args.model,
                args.out / key,
                mode,
                seed,
                train_rows,
                test_rows,
                batch_size=args.batch_size,
                accumulation=args.accumulation,
                steps=steps,
            )
            save_audit()
            torch.cuda.empty_cache()
    a, b = (audit["runs"][f"{args.seeds[0]}-{mode}"] for mode in ("fixed", "observe"))
    assert all(a[k] == b[k] for k in ("digest", "lr", "pairs"))
    audit["observe_parity"] = True
    save_audit()


if __name__ == "__main__":
    main()
