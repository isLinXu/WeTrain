"""Single-GPU SmolVLM LoRA control-plane verification with HF Trainer."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import (
    AutoProcessor,
    SmolVLMForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from wetrain import AdaptiveLRAgent, Experiment, FrozenLRAgent, InterventionPolicy
from wetrain.integrations import build_hf_trainer_callback

RATES = (0.0002, 0.0002, 0.0001, 0.0001, 0.00005, 0.00005)
COLORS = {"red": (235, 30, 30), "blue": (30, 30, 235), "green": (30, 190, 30)}


def dataset(processor, offsets):
    rows = []
    for offset in offsets:
        for answer, rgb in COLORS.items():
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "What is the dominant color? Answer with one word."},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
            image = Image.new("RGB", (128, 128), tuple(v + offset for v in rgb))
            row = dict(processor(text=prompt, images=[image], return_tensors="pt"))
            targets = processor.tokenizer(answer, add_special_tokens=False, return_tensors="pt").input_ids
            prefix = row["input_ids"]
            row["input_ids"] = torch.cat((prefix, targets), dim=1)
            row["labels"] = torch.cat((torch.full_like(prefix, -100), targets), dim=1)
            row["attention_mask"] = torch.ones_like(row["input_ids"])
            rows.append(row)
    return rows


class Trace(TrainerCallback):
    def __init__(self, *, manual=False, interrupt=False):
        self.rates = []
        self.manual = manual
        self.interrupt = interrupt

    def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        self.rates.append(float(optimizer.param_groups[0]["lr"]))

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if self.manual and state.global_step < len(RATES):
            optimizer.param_groups[0]["lr"] = RATES[state.global_step]
        if self.interrupt and state.global_step == 3:
            control.should_training_stop = True


def run(model_path, root, mode, train_rows, eval_rows, *, interrupt=False, resume=False):
    torch.cuda.reset_peak_memory_stats()
    set_seed(2027)
    model = SmolVLMForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*text_model.*\.(q_proj|v_proj)", task_type="CAUSAL_LM")
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=RATES[0])
    scheduler = torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lambda _: 1.0)
    trace = Trace(manual=mode == "manual", interrupt=interrupt)
    callbacks = [trace]
    if mode in {"observe", "agent", "resume", "adaptive"}:
        exp = (
            Experiment("vlm")
            .artifacts(root / "wetrain")
            .optimizer("adamw", learning_rate=RATES[0])
            .goal(primary_metric="loss", direction="min", max_steps=len(RATES))
        )
        if mode != "observe":
            exp.interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=RATES[-1], max_lr=RATES[0]))
            agent = (
                AdaptiveLRAgent(window=2, min_steps=3, min_lr=RATES[-1]) if mode == "adaptive" else FrozenLRAgent(RATES)
            )
            exp.agent(agent)
        callbacks.append(build_hf_trainer_callback(exp.bridge(), apply_learning_rate=mode != "observe"))
    args = TrainingArguments(
        output_dir=str(root / "native"),
        max_steps=len(RATES),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        logging_steps=1,
        save_steps=3,
        save_strategy="steps",
        remove_unused_columns=False,
        bf16=True,
        seed=2027,
        report_to=[],
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_rows,
        eval_dataset=eval_rows,
        data_collator=lambda rows: rows[0],
        callbacks=callbacks,
        optimizers=(optimizer, scheduler),
    )
    trainer.train(resume_from_checkpoint=str(root / "native" / "checkpoint-3") if resume else None)
    loss = None if interrupt else trainer.evaluate()["eval_loss"]
    assert loss is None or math.isfinite(loss)
    digest = hashlib.sha256()
    tunable = 0
    for p in model.parameters():
        if p.requires_grad:
            digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
            tunable += p.numel()
    interventions = None
    if len(callbacks) > 1:
        interventions = callbacks[-1].adapter.bridge.intervention_tracker.counts.get("adjust_learning_rate", 0)
    return dict(
        step=trainer.state.global_step,
        lr=trace.rates,
        digest=digest.hexdigest(),
        loss=loss,
        trainable_parameters=tunable,
        interventions=interventions,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = {"longest_edge": 512}
    processor.image_processor.do_image_splitting = False
    train_rows, eval_rows = dataset(processor, [-4, 0, 4]), dataset(processor, [8])
    results = {
        "environment": {
            "model_snapshot": Path(args.model).name,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "train_examples": len(train_rows),
            "eval_examples": len(eval_rows),
            "seed": 2027,
        }
    }

    def record(mode, **kwargs):
        result = run(
            args.model,
            args.out / ("resume" if mode in {"resume", "interrupted"} else mode),
            "resume" if mode == "interrupted" else mode,
            train_rows,
            eval_rows,
            **kwargs,
        )
        results[mode] = result
        (args.out / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
        torch.cuda.empty_cache()
        return result

    native, observe, manual, agent = [record(m) for m in ("native", "observe", "manual", "agent")]
    assert native["lr"] == observe["lr"] == [RATES[0]] * len(RATES)
    assert native["digest"] == observe["digest"] and native["loss"] == observe["loss"]
    assert manual["lr"] == agent["lr"] == list(RATES) and agent["interventions"] == 2
    assert manual["digest"] == agent["digest"] and manual["loss"] == agent["loss"]
    first = record("interrupted", interrupt=True)
    resumed = record("resume", resume=True)
    assert first["step"] == 3 and resumed["step"] == len(RATES)
    assert first["lr"] + resumed["lr"] == list(RATES)
    assert resumed["digest"] == agent["digest"] and resumed["loss"] == agent["loss"]
    assert resumed["interventions"] == 2
    adaptive = record("adaptive")
    assert adaptive["step"] == len(RATES) and adaptive["interventions"] > 0
    assert any(rate < RATES[0] for rate in adaptive["lr"])
    results["passed"] = True
    (args.out / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print("VLM control and resume checks passed", args.out / "audit.json")


if __name__ == "__main__":
    main()
