#!/usr/bin/env python3
"""Composite-fault outer-loop benchmark for stronger LLM agents (OpenAI-compatible API).

Unlike single-fault SFT where ``ReduceLROnPlateau`` often wins, these scenarios
combine competing telemetry signatures where naive plateau decay makes the wrong
decision:

* ``lr_low_plus_spike``: LR starts 100x too low (``1e-7``) with isolated bad-batch
  gradient spikes; plateau rules halve LR further, whereas a semantic agent should
  raise LR while treating isolated spikes separately.
* ``corrupt_divergence``: silent label shuffling in steps ``[50, 100)`` drops train
  loss only slowly while spiking held-out NLL; the optimal action is ``rollback``
  to the clean pre-corruption anchor rather than cutting LR permanently.
* ``eval_jitter_healthy``: healthy LR (``1e-5``) with a transient held-out NLL blip;
  tests restraint (``hold`` vs. unnecessary decay).

Reads API credentials purely from environment variables:
  ``AGENT_BASE_URL``  (e.g. https://api.openai.com/v1)
  ``AGENT_API_KEY``   (secret; never logged)
  ``AGENT_MODEL``     (e.g. gpt-4o / deepseek-chat / qwen-plus)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "At the end, write the final numeric answer on its own line as '#### <number>'."
)
SCENARIO_LR = {"lr_low_plus_spike": 1e-7, "corrupt_divergence": 1e-5, "eval_jitter_healthy": 1e-5}
LR_ENVELOPE = (1e-8, 1e-4)

AGENT_SYSTEM = """You are a senior ML training-operations agent supervising supervised fine-tuning of a language model.
Every 25 steps you receive a telemetry summary including:
  - current_lr, governance_lr_envelope
  - train_loss_window_mean and first-5 vs last-5 trend
  - grad_norm_preclip_window_mean, median, and max
  - heldout_nll_history and best_anchor (step, heldout_nll)
Note: isolated high max grad norm with normal median indicates a single noisy batch, NOT a need to cut LR.
A sharp held-out NLL jump while train loss stays moderate indicates data corruption; prefer "rollback" to the best pre-corruption anchor.
Stalled held-out NLL when LR is orders of magnitude below 1e-5 indicates under-training; prefer raising LR toward ~1e-5.
A single small held-out blip during an otherwise healthy downward trend should be ignored ("hold").

Reply with exactly one JSON object and no extra text:
{"diagnosis": "<one sentence>", "action": "hold|set_lr|rollback", "target_lr": <float or null>, "confidence": <0..1>}"""


def _extract_answer(text: str) -> str | None:
    if "####" in text:
        m = re.search(r"-?\d[\d,]*\.?\d*", text.split("####")[-1])
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-6)
    except ValueError:
        return False


class MCPStdioClient:
    def __init__(self, repo_src: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "wetrain.integrations.mcp_control_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, env=dict(os.environ, PYTHONPATH=repo_src), bufsize=1,
        )
        self._id = 0
        self.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}})

    def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def propose_lr(self, *, step: int, current_lr: float, target_lr: float, confidence: float, diagnosis: str) -> dict[str, Any]:
        resp = self.call("tools/call", {"name": "wetrain_propose_governed_lr", "arguments": {
            "step": step, "current_lr": current_lr, "target_lr": target_lr, "confidence": confidence,
            "diagnosis": diagnosis, "min_lr": LR_ENVELOPE[0], "max_lr": LR_ENVELOPE[1]}})
        return json.loads(resp["result"]["content"][0]["text"])

    def close(self) -> None:
        try:
            self.proc.stdin.close()  # type: ignore[union-attr]
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def chat(base_url: str, api_key: str, model: str, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any], float]:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 256}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"], out.get("usage", {}), (time.perf_counter() - t0) * 1e3


def parse_action(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if obj.get("action") in ("hold", "set_lr", "rollback") else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Local model directory or Hugging Face model ID")
    ap.add_argument("--arm", choices=["none", "rule", "llm_gov_clamp", "llm_ungov"], required=True)
    ap.add_argument("--scenario", choices=list(SCENARIO_LR), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--decision-interval", type=int, default=25)
    ap.add_argument("--val-n", type=int, default=128)
    ap.add_argument("--acc-n", type=int, default=200)
    ap.add_argument("--repo-src", default=str(Path(__file__).resolve().parents[1] / "src"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_url = os.environ.get("AGENT_BASE_URL", "")
    api_key = os.environ.get("AGENT_API_KEY", "")
    agent_model = os.environ.get("AGENT_MODEL", "")
    if args.arm.startswith("llm") and (not base_url or not agent_model):
        sys.exit("AGENT_BASE_URL and AGENT_MODEL must be set for LLM arms")

    import torch
    import torch.nn.functional as F  # noqa: N812
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from wetrain.agents import AdvisorProposal, AsyncNeuroSymbolicAdvisor, SymbolicGatePolicy

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 13)
    dev = "cuda"

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    model.config.use_cache = False

    train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=args.seed)
    test = load_dataset("openai/gsm8k", "main", split="test")
    val = test.select(range(args.val_n))
    acc_set = test.select(range(args.val_n, args.val_n + args.acc_n))

    def encode(q: str, a: str) -> tuple[list[int], int]:
        prompt = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a.replace("####", "\n####") + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: args.max_len]
        return ids, min(len(p_ids), len(ids))

    def batch_tensors(pairs: list[tuple[str, str]]) -> tuple[Any, Any, Any]:
        enc = [encode(q, a) for q, a in pairs]
        L = max(len(i) for i, _ in enc)
        ids = torch.full((len(enc), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(enc), L), dtype=torch.long)
        labels = torch.full((len(enc), L), -100, dtype=torch.long)
        for r, (i, p) in enumerate(enc):
            ids[r, : len(i)] = torch.tensor(i)
            mask[r, : len(i)] = 1
            labels[r, p : len(i)] = torch.tensor(i[p:])
        return ids.to(dev), mask.to(dev), labels.to(dev)

    def lm_loss(ids: Any, mask: Any, labels: Any) -> Any:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits
        return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def heldout_nll() -> float:
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, len(val), 32):
            sub = val.select(range(i, min(i + 32, len(val))))
            ids, mask, labels = batch_tensors(list(zip(sub["question"], sub["answer"], strict=True)))
            loss = lm_loss(ids, mask, labels)
            cnt = int((labels[:, 1:] != -100).sum())
            tot += float(loss) * cnt
            n += cnt
        model.train()
        return tot / max(n, 1)

    @torch.no_grad()
    def accuracy() -> float:
        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
                                           tokenize=False, add_generation_prompt=True) for q in acc_set["question"]]
        golds = [a.split("####")[-1].strip().replace(",", "") for a in acc_set["answer"]]
        correct = 0
        for i in range(0, len(prompts), 100):
            b = tok(prompts[i : i + 100], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(**b, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
            for t, gold in zip(tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True), golds[i : i + 100], strict=True):
                correct += int(_same_number(_extract_answer(t), gold))
        tok.padding_side = "right"
        model.config.use_cache = False
        return correct / len(prompts)

    opt = torch.optim.AdamW(model.parameters(), lr=SCENARIO_LR[args.scenario], weight_decay=0.0)
    gate_policy = SymbolicGatePolicy(
        min_lr=LR_ENVELOPE[0], max_lr=LR_ENVELOPE[1], max_relative_lr_ratio=2.5, clamp_to_safe_bounds=True
    )

    def snapshot() -> dict[str, Any]:
        return {"model": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
                "opt": copy.deepcopy(opt.state_dict())}

    val_hist = [(0, heldout_nll())]
    best = {"step": 0, "nll": val_hist[0][1], "state": snapshot()}
    plateau_best = val_hist[0][1]
    win_loss: list[float] = []
    win_gn: list[float] = []
    decisions: list[dict[str, Any]] = []
    train_pairs = list(zip(train["question"], train["answer"], strict=True))
    cursor = 0
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        pairs = train_pairs[cursor : cursor + args.batch]
        cursor = (cursor + args.batch) % (len(train_pairs) - args.batch)
        if args.scenario == "corrupt_divergence" and 50 <= step < 100:
            pairs = [(q, train_pairs[rng.randrange(len(train_pairs))][1]) for q, _ in pairs]
        ids, mask, labels = batch_tensors(pairs)
        loss = lm_loss(ids, mask, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.scenario == "lr_low_plus_spike" and step in (75, 175):
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(25.0)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        win_loss.append(float(loss))
        win_gn.append(gn)

        if step % args.decision_interval != 0 or step == args.steps:
            continue
        raw_nll = heldout_nll()
        obs_nll = raw_nll + (0.04 if args.scenario == "eval_jitter_healthy" and step == 100 else 0.0)
        val_hist.append((step, round(obs_nll, 4)))
        if raw_nll < best["nll"]:
            best = {"step": step, "nll": raw_nll, "state": snapshot()}
        cur_lr = opt.param_groups[0]["lr"]
        s_gn = sorted(win_gn)
        telemetry = {
            "step": step, "total_steps": args.steps, "current_lr": cur_lr,
            "train_loss_window_mean": round(sum(win_loss) / len(win_loss), 4),
            "train_loss_first5_vs_last5": [round(sum(win_loss[:5]) / 5, 4), round(sum(win_loss[-5:]) / 5, 4)],
            "grad_norm_mean": round(sum(win_gn) / len(win_gn), 3),
            "grad_norm_median": round(s_gn[len(s_gn) // 2], 3),
            "grad_norm_max": round(s_gn[-1], 3),
            "heldout_nll_history": val_hist,
            "best_anchor": {"step": best["step"], "heldout_nll": round(best["nll"], 4)},
            "governance_lr_envelope": list(LR_ENVELOPE) if args.arm == "llm_gov_clamp" else None,
        }
        win_loss, win_gn = [], []
        action: dict[str, Any] = {"action": "hold"}
        clamped_flag = False
        if args.arm == "rule":
            if obs_nll < plateau_best - 1e-3:
                plateau_best = obs_nll
            else:
                action = {"action": "set_lr", "target_lr": cur_lr * 0.5}
        elif args.arm.startswith("llm"):
            text, usage, ms = chat(base_url, api_key, agent_model, [
                {"role": "system", "content": AGENT_SYSTEM},
                {"role": "user", "content": json.dumps(telemetry)},
            ])
            parsed = parse_action(text) or {"action": "hold"}
            if args.arm == "llm_gov_clamp" and parsed["action"] == "set_lr":
                tgt = float(parsed.get("target_lr") or 0.0)
                prop = AdvisorProposal(step=step, action="adjust_learning_rate",
                                       confidence=float(parsed.get("confidence") or 0.9),
                                       diagnosis=str(parsed.get("diagnosis", "")), target_lr=tgt)
                with AsyncNeuroSymbolicAdvisor(diagnosis_fn=lambda *_, _p=prop: _p, policy=gate_policy) as adv:
                    adv.submit_telemetry(step=step, metrics={}, current_lr=cur_lr)
                    ver = adv.poll_verified(wait=True, timeout=2.0)
                if ver is not None and ver.clamped_lr is not None:
                    clamped_flag = ver.clamped_lr != tgt
                    parsed = dict(parsed, target_lr=ver.clamped_lr)
                else:
                    parsed = {"action": "hold"}
            action = parsed
        applied = "hold"
        if action["action"] == "set_lr" and action.get("target_lr"):
            tgt = float(action["target_lr"])
            if math.isfinite(tgt) and tgt > 0:
                for g in opt.param_groups:
                    g["lr"] = tgt
                applied = f"set_lr:{tgt:.3e}"
        elif action["action"] == "rollback":
            keep = opt.param_groups[0]["lr"]
            model.load_state_dict(best["state"]["model"])
            opt.load_state_dict(best["state"]["opt"])
            for g in opt.param_groups:
                g["lr"] = keep
            applied = f"rollback:{best['step']}"
        decisions.append({"step": step, "applied": applied, "clamped": clamped_flag, "lr_after": opt.param_groups[0]["lr"]})

    final_nll = heldout_nll()
    acc = accuracy()
    res = {
        "arm": args.arm, "scenario": args.scenario, "seed": args.seed,
        "agent_model": agent_model if args.arm.startswith("llm") else None,
        "final_heldout_nll": final_nll, "final_accuracy": acc, "decisions": decisions,
        "wall_s": time.perf_counter() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("COMPOSITE_RESULT", json.dumps({k: res[k] for k in ("arm", "scenario", "seed", "final_heldout_nll", "final_accuracy")}), flush=True)


if __name__ == "__main__":
    main()
