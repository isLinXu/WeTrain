#!/usr/bin/env python3
"""Matched A/B GRPO Benchmark on Qwen/Qwen3.5-4B: Bare PyTRIO vs WeTrain Full Stack.

Compares two arms on the exact same 16-problem math verification pool and model:
- **Arm A (`bare-pytrio-grpo`)**: round-robin prompts, static ``group_size``,
  no curriculum allocation, no spectral collapse monitoring.
- **Arm B (`wetrain-fullstack-grpo`)**: ``RLVRCurriculumController`` dynamic
  golden-zone budget allocation + ``PreCommitGate`` + ``CollapseSpectralMonitor``
  + ``PrimalDualController`` + ``FlightRecorder`` (+ post-run What-If Replay).

Logs both runs to SwanLab project ``wetrain-pytrio-benchmark``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytrio as trio

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from pytrio_grpo.train_grpo_async import (  # noqa: E402
    BUILTIN_PROBLEMS,
    build_grpo_datum,
    get_stop_sequences,
    load_verifier,
    run_prompt_rollout,
)

from wetrain.agents import CollapseSpectralMonitor  # noqa: E402
from wetrain.governance import (  # noqa: E402
    FlightRecorder,
    FlightReplayer,
    PreCommitGate,
    PreCommitGatePolicy,
)
from wetrain.orchestration.pareto_primal_dual import (  # noqa: E402
    DualConstraint,
    PrimalDualController,
)
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController  # noqa: E402

trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)


async def _retry_async(fn: Any, *, max_attempts: int = 4, base_delay: float = 3.0) -> Any:
    """Retry transient PyTRIO remote actor/network timeouts with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"[retry {attempt}/{max_attempts}] transient error {type(exc).__name__}: {exc} "
                f"-> sleeping {delay:.1f}s",
                flush=True,
            )
            await asyncio.sleep(delay)
    raise RuntimeError(f"Unreachable retry failure: {last_exc}")


async def _get_sampling_client_with_retry(training_client: Any) -> Any:
    return await _retry_async(
        lambda: asyncio.to_thread(training_client.save_weights_and_get_sampling_client)
    )


def extract_gsm8k_answer(raw_answer: str) -> str:
    """Extract canonical final numeric answer after '####' in GSM8K."""
    if "####" in raw_answer:
        return raw_answer.split("####")[-1].strip().replace(",", "")
    return raw_answer.strip().replace(",", "")


def load_benchmark_problems(
    *,
    dataset: str,
    split: str,
    num_problems: int,
    offset: int = 0,
    jsonl_path: Path | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load problems from official ``gsm8k``, ``math500``, ``mbpp``, JSONL, or built-in set."""
    if dataset == "builtin":
        return [
            {"id": f"builtin_{idx:03d}", **row}
            for idx, row in enumerate(BUILTIN_PROBLEMS[:num_problems])
        ]

    if dataset == "jsonl":
        if jsonl_path is None or not jsonl_path.is_file():
            raise FileNotFoundError(f"JSONL dataset not found: {jsonl_path}")
        rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                item: dict[str, Any] = {
                    "id": str(obj.get("id", f"jsonl_{idx:03d}")),
                    "question": str(obj["question"]),
                    "answer": str(obj.get("answer", "")),
                }
                for extra_key in ("test_list", "test_imports", "test_script", "entry_point", "prompt_prefix"):
                    if extra_key in obj:
                        item[extra_key] = obj[extra_key]
                rows.append(item)
        return rows[offset : offset + num_problems]

    if dataset in ("gsm8k", "math500", "mbpp", "humaneval", "arc_challenge"):
        hf_map = {
            "gsm8k": ("openai/gsm8k", "main"),
            "math500": ("HuggingFaceH4/MATH-500", "default"),
            "mbpp": ("google-research-datasets/mbpp", "sanitized"),
            "humaneval": ("openai/openai_humaneval", "openai_humaneval"),
            "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge"),
        }
        hf_dataset, hf_config = hf_map[dataset]
        cache_file = (
            cache_dir / f"{dataset}_{split}_{offset}_{num_problems}.jsonl"
            if cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.is_file():
            return load_benchmark_problems(
                dataset="jsonl",
                split=split,
                num_problems=num_problems,
                offset=0,
                jsonl_path=cache_file,
            )

        collected: list[dict[str, Any]] = []
        cursor = offset
        while len(collected) < num_problems:
            chunk = min(100, num_problems - len(collected))
            query = urllib.parse.urlencode(
                {
                    "dataset": hf_dataset,
                    "config": hf_config,
                    "split": split,
                    "offset": cursor,
                    "length": chunk,
                }
            )
            url = f"https://datasets-server.huggingface.co/rows?{query}"
            payload = None
            for attempt in range(1, 5):
                try:
                    try:
                        import httpx

                        resp_h = httpx.get(url, timeout=30.0, follow_redirects=True)
                        resp_h.raise_for_status()
                        payload = resp_h.json()
                    except ImportError:
                        with urllib.request.urlopen(url, timeout=30) as resp:
                            payload = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(1.5 * attempt)
            assert isinstance(payload, dict)
            batch_rows = payload.get("rows", [])
            if not batch_rows:
                break
            for item in batch_rows:
                row = item["row"]
                row_idx = int(item.get("row_idx", cursor))
                if dataset == "mbpp":
                    test_list = [str(x) for x in row.get("test_list", [])]
                    test_imports = [str(x) for x in row.get("test_imports", [])]
                    sample_assert = test_list[0] if test_list else ""
                    question_text = (
                        f"{row['prompt']}\n"
                        f"Your code must pass tests such as: `{sample_assert}`.\n"
                        "Provide only the Python implementation inside a ```python ... ``` code block."
                    )
                    collected.append(
                        {
                            "id": f"mbpp_{split}_{row.get('task_id', row_idx)}",
                            "question": question_text,
                            "answer": "\n".join(test_list),
                            "test_list": test_list,
                            "test_imports": test_imports,
                        }
                    )
                elif dataset == "humaneval":
                    prompt_code = str(row["prompt"])
                    entry_point = str(row["entry_point"])
                    test_script = str(row["test"])
                    question_text = (
                        "Complete the following Python function accurately.\n"
                        "Return the complete Python function (including imports and signature) "
                        "inside a ```python ... ``` code block.\n\n"
                        f"```python\n{prompt_code}```"
                    )
                    collected.append(
                        {
                            "id": str(row.get("task_id", f"humaneval_{row_idx:04d}")),
                            "question": question_text,
                            "answer": entry_point,
                            "test_script": test_script,
                            "entry_point": entry_point,
                            "prompt_prefix": prompt_code,
                        }
                    )
                elif dataset == "arc_challenge":
                    choices = row.get("choices", {})
                    labels = choices.get("label", [])
                    texts = choices.get("text", [])
                    opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
                    question_text = (
                        f"{row['question']}\n\nOptions:\n{opts}\n\n"
                        "Reason briefly and put ONLY the final option letter (e.g. A, B, C, or D) inside \\boxed{}."
                    )
                    collected.append(
                        {
                            "id": f"arc_{row.get('id', row_idx)}",
                            "question": question_text,
                            "answer": str(row["answerKey"]).strip(),
                        }
                    )
                else:
                    question_text = str(row.get("question") or row.get("problem") or "")
                    raw_ans = str(row["answer"])
                    ans_text = extract_gsm8k_answer(raw_ans) if dataset == "gsm8k" else raw_ans.strip()
                    collected.append(
                        {
                            "id": f"{dataset}_{split}_{row_idx:04d}",
                            "question": question_text,
                            "answer": ans_text,
                        }
                    )
            cursor += len(batch_rows)

        if cache_file is not None and collected:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with cache_file.open("w", encoding="utf-8") as fh:
                for row in collected:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return collected

    raise ValueError(f"Unsupported dataset: {dataset!r}")


async def _evaluate_heldout_pass1(
    *,
    training_client: Any,
    tokenizer: Any,
    eval_problems: list[dict[str, str]],
    max_tokens: int,
    stop_seqs: list[str],
    verifier: Any,
    concurrency: int = 8,
) -> dict[str, float]:
    """Deterministic greedy Pass@1 evaluation on a strictly held-out test set."""
    if not eval_problems:
        return {}
    sampling_client = await _get_sampling_client_with_retry(training_client)
    greedy_params = trio.SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        stop=stop_seqs,
    )
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _eval_one(row: dict[str, str]) -> tuple[float, int]:
        async with sem:
            _ptoks, samples = await _retry_async(
                lambda: run_prompt_rollout(
                    sampling_client=sampling_client,
                    tokenizer=tokenizer,
                    row=row,
                    sampling_params=greedy_params,
                    group_size=1,
                    verifier=verifier,
                )
            )
            if not samples:
                return 0.0, 0
            return (1.0 if samples[0].reward > 0.5 else 0.0), len(samples[0].tokens)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(_eval_one(row) for row in eval_problems))
    correct = sum(r for r, _ in results)
    mean_tokens = sum(toks for _, toks in results) / max(1, len(results))
    return {
        "eval/heldout_pass1": correct / max(1, len(results)),
        "eval/heldout_correct": float(correct),
        "eval/heldout_total": float(len(results)),
        "eval/heldout_mean_tokens": mean_tokens,
        "eval/seconds": time.perf_counter() - t0,
    }


async def _run_arm(
    *,
    arm_name: str,
    use_wetrain: bool,
    args: argparse.Namespace,
    verifier: Any,
    problems: list[dict[str, str]],
    eval_problems: list[dict[str, str]],
) -> dict[str, Any]:
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()
    stop_seqs = get_stop_sequences(tokenizer)
    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=0.95,
        stop=stop_seqs,
    )

    problem_by_id = {p["id"]: p for p in problems}
    all_ids = [p["id"] for p in problems]

    curriculum = RLVRCurriculumController(
        min_group_size=args.min_group_size,
        max_group_size=args.group_size,
        golden_low=0.15,
        golden_high=0.85,
        exploration_bonus=0.25,
    )
    gate = PreCommitGate(PreCommitGatePolicy(max_loss_ratio=4.0))
    collapse_monitor = CollapseSpectralMonitor()
    primal_dual = PrimalDualController(
        [
            DualConstraint(
                name="length",
                metric="mean_response_tokens",
                target_limit=float(args.max_tokens) * 0.75,
                dual_lr=0.05,
                initial_lambda=0.02,
            )
        ]
    )
    flight_path = args.artifact_dir / f"{arm_name}.wtflight.jsonl"
    flight_path.parent.mkdir(parents=True, exist_ok=True)
    if flight_path.exists():
        flight_path.unlink()
    recorder = FlightRecorder(flight_path) if use_wetrain else None

    swanlab_run = None
    swanlab_url: str | None = None
    if args.swanlab_mode != "disabled":
        import swanlab

        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=arm_name,
            mode=args.swanlab_mode,
            config={
                "arm": arm_name,
                "use_wetrain": use_wetrain,
                "base_model": args.base_model,
                "lora_rank": args.lora_rank,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "group_size": args.group_size,
                "min_group_size": args.min_group_size,
                "max_tokens": args.max_tokens,
            },
        )
        public = getattr(swanlab_run, "public", None)
        cloud = getattr(public, "cloud", None)
        swanlab_url = getattr(cloud, "experiment_url", None)

    total_rollouts = 0
    total_effective_rollouts = 0
    total_groups = 0
    total_degenerate_groups = 0
    total_correct = 0
    step_logs: list[dict[str, Any]] = []
    eval_logs: list[dict[str, Any]] = []

    # Step 0 held-out baseline evaluation before any gradient updates.
    if eval_problems:
        eval0 = await _evaluate_heldout_pass1(
            training_client=training_client,
            tokenizer=tokenizer,
            eval_problems=eval_problems,
            max_tokens=args.max_tokens,
            stop_seqs=stop_seqs,
            verifier=verifier,
        )
        eval_logs.append({"step": 0, **eval0})
        print(
            f"[{arm_name} eval@step 0] heldout_pass1={eval0['eval/heldout_pass1']*100:.1f}% "
            f"({int(eval0['eval/heldout_correct'])}/{int(eval0['eval/heldout_total'])}) "
            f"mean_tokens={eval0['eval/heldout_mean_tokens']:.1f} ({eval0['eval/seconds']:.1f}s)",
            flush=True,
        )
        if swanlab_run is not None:
            import swanlab

            swanlab.log(eval0, step=0)

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        sampling_client = await _get_sampling_client_with_retry(training_client)

        if use_wetrain:
            plans = curriculum.select_batch(all_ids, batch_size=args.batch_size)
            selected = [(problem_by_id[p.problem_id], p.group_size) for p in plans]
        else:
            start = ((step - 1) * args.batch_size) % len(problems)
            selected = [
                (problems[(start + i) % len(problems)], args.group_size)
                for i in range(args.batch_size)
            ]

        async def _rollout_one(row: dict[str, str], gsize: int, sc: Any = sampling_client) -> Any:
            return await _retry_async(
                lambda: run_prompt_rollout(
                    sampling_client=sc,
                    tokenizer=tokenizer,
                    row=row,
                    sampling_params=sampling_params,
                    group_size=gsize,
                    verifier=verifier,
                )
            )

        rollout_results = await asyncio.gather(
            *(_rollout_one(row, gsize) for row, gsize in selected)
        )

        datums: list[trio.Datum] = []
        step_rollouts = 0
        step_effective = 0
        step_degenerate = 0
        step_correct = 0
        step_texts: list[str] = []
        step_token_lens: list[int] = []

        for (row, _gsize), (prompt_tokens, samples) in zip(selected, rollout_results, strict=True):
            rewards = [s.reward for s in samples]
            correct_cnt = sum(1 for r in rewards if r > 0.5)
            step_rollouts += len(samples)
            step_correct += correct_cnt
            step_texts.extend(s.text for s in samples)
            step_token_lens.extend(len(s.tokens) for s in samples)

            if use_wetrain:
                curriculum.update(row["id"], correct_count=correct_cnt, total_count=len(samples))

            is_degen = (max(rewards) - min(rewards)) < 1e-6 if rewards else True
            if is_degen:
                step_degenerate += 1
            else:
                step_effective += len(samples)
                for sample in samples:
                    if sample.tokens:
                        datums.append(build_grpo_datum(prompt_tokens, sample))

        total_rollouts += step_rollouts
        total_effective_rollouts += step_effective
        total_groups += len(selected)
        total_degenerate_groups += step_degenerate
        total_correct += step_correct

        mean_reward = step_correct / max(1, step_rollouts)
        mean_tokens = sum(step_token_lens) / max(1, len(step_token_lens))
        degen_rate = step_degenerate / max(1, len(selected))
        eff_ratio = step_effective / max(1, step_rollouts)

        loss_val = 0.0
        committed = False
        if datums:
            async def _fwdbwd(batch: list[trio.Datum] = datums) -> Any:
                fut = await training_client.forward_backward_async(batch, loss_fn="importance_sampling")
                return await fut

            async def _opt() -> Any:
                fut = await training_client.optim_step_async(trio.AdamParams(learning_rate=args.learning_rate))
                return await fut

            fwd_res = await _retry_async(_fwdbwd)
            raw_metrics = getattr(fwd_res, "metrics", {}) or {}
            loss_val = float(raw_metrics.get("loss:sum", raw_metrics.get("loss", 0.0)))
            if use_wetrain:
                dec = gate.evaluate(step=step, metrics={"loss": loss_val})
                if dec.commit:
                    await _retry_async(_opt)
                    committed = True
            else:
                await _retry_async(_opt)
                committed = True

        collapse_rep = collapse_monitor.observe(step=step, rollout_texts=step_texts)
        dual_sum = primal_dual.update({"mean_response_tokens": mean_tokens})
        elapsed = time.perf_counter() - t0

        step_metrics = {
            "reward/mean": mean_reward,
            "rollout/count": float(step_rollouts),
            "rollout/effective_ratio": eff_ratio,
            "rollout/degenerate_group_rate": degen_rate,
            "rollout/mean_tokens": mean_tokens,
            "spectral/compression_ratio": collapse_rep.metrics.get("mean_compression_ratio", 1.0),
            "spectral/distinct_4gram": collapse_rep.metrics.get("mean_distinct_4gram", 1.0),
            "dual/length_lambda": dual_sum.multipliers["length"],
            "loss": loss_val,
            "step_seconds": elapsed,
        }
        if recorder is not None:
            recorder.record(step=step, learning_rate=args.learning_rate, metrics=step_metrics)

        if swanlab_run is not None:
            import swanlab

            swanlab.log(step_metrics, step=step)

        print(
            f"[{arm_name} step {step}/{args.steps}] reward={mean_reward:.3f} "
            f"rollouts={step_rollouts} eff={eff_ratio*100:.1f}% degen={degen_rate*100:.1f}% "
            f"comp={step_metrics['spectral/compression_ratio']:.3f} commit={committed} ({elapsed:.1f}s)",
            flush=True,
        )
        step_logs.append({"step": step, **step_metrics, "committed": committed, "collapse_severity": collapse_rep.severity})

        if eval_problems and (
            (args.eval_every > 0 and step % args.eval_every == 0) or step == args.steps
        ):
            eval_now = await _evaluate_heldout_pass1(
                training_client=training_client,
                tokenizer=tokenizer,
                eval_problems=eval_problems,
                max_tokens=args.max_tokens,
                stop_seqs=stop_seqs,
                verifier=verifier,
            )
            eval_logs.append({"step": step, **eval_now})
            print(
                f"[{arm_name} eval@step {step}] heldout_pass1={eval_now['eval/heldout_pass1']*100:.1f}% "
                f"({int(eval_now['eval/heldout_correct'])}/{int(eval_now['eval/heldout_total'])}) "
                f"mean_tokens={eval_now['eval/heldout_mean_tokens']:.1f} ({eval_now['eval/seconds']:.1f}s)",
                flush=True,
            )
            if swanlab_run is not None:
                import swanlab

                swanlab.log(eval_now, step=step)

    replay_summary: dict[str, Any] | None = None
    if use_wetrain:
        replay_summary = FlightReplayer().replay(
            flight_path,
            candidate_policy=PreCommitGatePolicy(max_loss_ratio=2.5),
        ).to_dict()

    if swanlab_run is not None:
        import swanlab

        swanlab.finish()

    return {
        "arm": arm_name,
        "use_wetrain": use_wetrain,
        "swanlab_url": swanlab_url,
        "total_rollouts": total_rollouts,
        "total_effective_rollouts": total_effective_rollouts,
        "effective_rollout_ratio": round(total_effective_rollouts / max(1, total_rollouts), 4),
        "degenerate_group_rate": round(total_degenerate_groups / max(1, total_groups), 4),
        "overall_pass_rate": round(total_correct / max(1, total_rollouts), 4),
        "heldout_eval": eval_logs,
        "curriculum_summary": curriculum.summary() if use_wetrain else None,
        "replay_summary": replay_summary,
        "steps": step_logs,
    }


async def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    verifier_file = (
        _THIS_DIR.parent / "pytrio_code_rl" / "mbpp_verifier.py"
        if args.dataset in ("mbpp", "humaneval")
        else _THIS_DIR / "verifier.py"
    )
    verifier = load_verifier(verifier_file)
    problems = load_benchmark_problems(
        dataset=args.dataset,
        split=args.split,
        num_problems=args.num_problems,
        offset=args.offset,
        jsonl_path=args.dataset_jsonl,
        cache_dir=args.artifact_dir / "dataset_cache",
    )
    eval_problems: list[dict[str, str]] = []
    if args.eval_problems > 0:
        eval_problems = load_benchmark_problems(
            dataset=args.dataset if args.dataset != "builtin" else "gsm8k",
            split=args.eval_split,
            num_problems=args.eval_problems,
            offset=args.eval_offset,
            jsonl_path=args.dataset_jsonl,
            cache_dir=args.artifact_dir / "dataset_cache",
        )
    print(
        f"[benchmark] Loaded {len(problems)} train problems (dataset={args.dataset}, split={args.split}, offset={args.offset}) "
        f"+ {len(eval_problems)} held-out eval problems (split={args.eval_split}, offset={args.eval_offset})",
        flush=True,
    )
    tag_part = f"{args.tag}-" if args.tag else ""
    prefix = f"{args.dataset}-{tag_part}" if args.dataset != "builtin" else tag_part
    bare_res: dict[str, Any] | None = None
    wetrain_res: dict[str, Any] | None = None
    if args.arms in ("bare", "both"):
        bare_res = await _run_arm(
            arm_name=f"{prefix}bare-pytrio-grpo",
            use_wetrain=False,
            args=args,
            verifier=verifier,
            problems=problems,
            eval_problems=eval_problems,
        )
    if args.arms in ("wetrain", "both"):
        wetrain_res = await _run_arm(
            arm_name=f"{prefix}wetrain-fullstack-grpo",
            use_wetrain=True,
            args=args,
            verifier=verifier,
            problems=problems,
            eval_problems=eval_problems,
        )
    comparison: dict[str, Any] = {}
    if bare_res is not None and wetrain_res is not None:
        rollout_saving = 1.0 - (wetrain_res["total_rollouts"] / max(1, bare_res["total_rollouts"]))
        comparison = {
            "rollout_budget_saved_ratio": round(rollout_saving, 4),
            "bare_effective_rollout_ratio": bare_res["effective_rollout_ratio"],
            "wetrain_effective_rollout_ratio": wetrain_res["effective_rollout_ratio"],
            "bare_degenerate_group_rate": bare_res["degenerate_group_rate"],
            "wetrain_degenerate_group_rate": wetrain_res["degenerate_group_rate"],
            "bare_pass_rate": bare_res["overall_pass_rate"],
            "wetrain_pass_rate": wetrain_res["overall_pass_rate"],
            "bare_final_heldout_pass1": (
                bare_res["heldout_eval"][-1]["eval/heldout_pass1"] if bare_res["heldout_eval"] else None
            ),
            "wetrain_final_heldout_pass1": (
                wetrain_res["heldout_eval"][-1]["eval/heldout_pass1"]
                if wetrain_res["heldout_eval"]
                else None
            ),
        }
    result = {
        "dataset": args.dataset,
        "split": args.split,
        "num_problems": len(problems),
        "eval_problems": len(eval_problems),
        "base_model": args.base_model,
        "steps": args.steps,
        "bare": bare_res,
        "wetrain": wetrain_res,
        "comparison": comparison,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched A/B GRPO Benchmark on PyTRIO")
    parser.add_argument(
        "--dataset",
        choices=("gsm8k", "math500", "mbpp", "humaneval", "arc_challenge", "jsonl", "builtin"),
        default="gsm8k",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-problems", type=int, default=48)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-problems", type=int, default=32)
    parser.add_argument("--eval-offset", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=12)
    parser.add_argument("--tag", default="large24")
    parser.add_argument("--arms", choices=("bare", "wetrain", "both"), default="both")
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--artifact-dir", type=Path, default=Path("/tmp/wetrain_grpo_bench"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-benchmark")
    args = parser.parse_args()

    result = asyncio.run(_run_benchmark(args))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
