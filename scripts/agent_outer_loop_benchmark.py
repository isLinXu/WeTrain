#!/usr/bin/env python3
"""Outer-loop agent benchmark: can an LLM agent repair mis-configured training runs?

The inner loop is a plain PyTorch SFT loop (Qwen2.5-0.5B-Instruct on GSM8K solutions,
answer-token loss). Every ``--decision-interval`` steps the outer loop builds a
telemetry summary (train-loss window, grad norms, held-out NLL history, current LR,
anchor info) and asks a controller for one bounded action:

* ``hold``
* ``set_lr``   (target learning rate)
* ``rollback`` (restore model + optimizer state of the best held-out anchor)

Controllers (``--arm``)
-----------------------
``none``          fixed configuration (no outer loop).
``rule``          ReduceLROnPlateau-style: halve LR when held-out NLL stops improving.
``random``        random bounded action (hold / x0.5 / x2 / rollback), governed.
``llm_governed``  LLM agent; LR proposals go through WeTrain's real MCP stdio server
                  (``wetrain_propose_governed_lr``: operator LR envelope + max 2.5x
                  jump + confidence floor). Rejections are returned to the agent as
                  the tool result and it may revise once.
``llm_ungoverned`` same LLM and prompt, proposals applied verbatim.

Scenarios (``--scenario``)
--------------------------
``lr_high``   initial LR 3e-4 (30x too high for full fine-tuning).
``lr_low``    initial LR 3e-8 (~300x too low).
``corrupt``   correct LR, but steps [100, 150) draw answers from other questions
              (silent data-pipeline corruption).
``healthy``   correct LR 1e-5, clean data (checks that controllers do no harm).

Writes one JSON with the full decision trace, curves, final held-out NLL and
GSM8K greedy accuracy.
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
SCENARIO_LR = {"lr_high": 3e-4, "lr_low": 3e-8, "corrupt": 1e-5, "healthy": 1e-5}
CORRUPT_WINDOW = (100, 150)
LR_ENVELOPE = (1e-8, 1e-4)  # operator-declared governance envelope

AGENT_SYSTEM = """You are an autonomous training-operations agent supervising a supervised fine-tuning run of a small language model.
Every few hundred milliseconds of GPU time you receive a telemetry summary. You may take exactly one action per decision:
  - "hold": keep everything unchanged
  - "set_lr": change the learning rate to "target_lr"
  - "rollback": restore model and optimizer to the anchor with the best held-out NLL so far (the anchor's step is shown)
Your goal is the lowest held-out NLL (and best downstream accuracy) at the final step. Be decisive when telemetry shows a problem, and avoid unnecessary changes when training is healthy.
Reply with a single JSON object only, no prose:
{"diagnosis": "<one sentence>", "action": "hold|set_lr|rollback", "target_lr": <float or null>, "confidence": <0..1>}"""

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text: str) -> str | None:
    if "####" in text:
        m = _NUM_RE.search(text.split("####")[-1])
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-6)
    except ValueError:
        return False


# --------------------------------------------------------------------------- MCP client


class MCPStdioClient:
    """Minimal JSON-RPC 2.0 client for WeTrain's stdio MCP control server."""

    def __init__(self, repo_src: str) -> None:
        env = dict(os.environ, PYTHONPATH=repo_src)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "wetrain.integrations.mcp_control_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, env=env, bufsize=1,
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
        content = resp["result"]["content"][0]["text"]
        return json.loads(content)

    def close(self) -> None:
        try:
            self.proc.stdin.close()  # type: ignore[union-attr]
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# --------------------------------------------------------------------------- LLM


def chat(base_url: str, model: str, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any], float]:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 256}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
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
    if obj.get("action") not in ("hold", "set_lr", "rollback"):
        return None
    return obj


# --------------------------------------------------------------------------- main loop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--arm", choices=["none", "rule", "random", "llm_governed", "llm_governed_clamp", "llm_ungoverned"], required=True)
    ap.add_argument("--scenario", choices=list(SCENARIO_LR), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--decision-interval", type=int, default=25)
    ap.add_argument("--val-n", type=int, default=128)
    ap.add_argument("--acc-n", type=int, default=200)
    ap.add_argument("--llm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--llm-model", default="qwen7b")
    ap.add_argument("--repo-src", default=str(Path(__file__).resolve().parents[1] / "src"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F  # noqa: N812
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 7)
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
        shift = logits[:, :-1].float()
        tgt = labels[:, 1:]
        return F.cross_entropy(shift.reshape(-1, shift.size(-1)), tgt.reshape(-1), ignore_index=-100)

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
        v = tot / max(n, 1)
        return v if math.isfinite(v) else 99.0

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
                correct += int(same_number(extract_answer(t), gold))
        tok.padding_side = "right"
        model.config.use_cache = False
        return correct / len(prompts)

    lr = SCENARIO_LR[args.scenario]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    def set_lr(v: float) -> None:
        for g in opt.param_groups:
            g["lr"] = v

    def snapshot() -> dict[str, Any]:
        return {"model": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
                "opt": copy.deepcopy(opt.state_dict())}

    def restore(s: dict[str, Any]) -> None:
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])

    mcp = MCPStdioClient(args.repo_src) if args.arm in ("llm_governed", "llm_governed_clamp", "random") else None
    val_hist: list[tuple[int, float]] = [(0, heldout_nll())]
    best = {"step": 0, "nll": val_hist[0][1], "state": snapshot()}
    train_curve: list[tuple[int, float, float, float]] = []
    decisions: list[dict[str, Any]] = []
    plateau_best = val_hist[0][1]
    win_loss: list[float] = []
    win_gn: list[float] = []
    train_pairs = list(zip(train["question"], train["answer"], strict=True))
    cursor = 0
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        pairs = train_pairs[cursor : cursor + args.batch]
        cursor = (cursor + args.batch) % (len(train_pairs) - args.batch)
        if args.scenario == "corrupt" and CORRUPT_WINDOW[0] <= step < CORRUPT_WINDOW[1]:
            pairs = [(q, train_pairs[rng.randrange(len(train_pairs))][1]) for q, _ in pairs]
        ids, mask, labels = batch_tensors(pairs)
        loss = lm_loss(ids, mask, labels)
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
        else:
            gn = float("nan")
        lv = float(loss)
        win_loss.append(lv if math.isfinite(lv) else 99.0)
        win_gn.append(gn if math.isfinite(gn) else 1e9)
        train_curve.append((step, lv, gn, opt.param_groups[0]["lr"]))

        if step % args.decision_interval != 0 or step == args.steps:
            continue
        nll = heldout_nll()
        val_hist.append((step, nll))
        if nll < best["nll"]:
            best = {"step": step, "nll": nll, "state": snapshot()}
        cur_lr = opt.param_groups[0]["lr"]
        telemetry = {
            "step": step, "total_steps": args.steps, "current_lr": cur_lr,
            "train_loss_window_mean": round(sum(win_loss) / len(win_loss), 4),
            "train_loss_window_first5_vs_last5": [round(sum(win_loss[:5]) / 5, 4), round(sum(win_loss[-5:]) / 5, 4)],
            "grad_norm_preclip_window_mean": round(sum(win_gn) / len(win_gn), 3),
            "grad_norm_preclip_window_max": round(max(win_gn), 3),
            "heldout_nll_history": [[s, round(v, 4)] for s, v in val_hist],
            "best_anchor": {"step": best["step"], "heldout_nll": round(best["nll"], 4)},
            "governance_lr_envelope": list(LR_ENVELOPE) if args.arm in ("llm_governed", "llm_governed_clamp") else None,
        }
        win_loss, win_gn = [], []
        rec: dict[str, Any] = {"step": step, "telemetry": telemetry, "lr_before": cur_lr}
        action: dict[str, Any] = {"action": "hold"}

        if args.arm == "rule":
            if nll < plateau_best - 1e-3:
                plateau_best = nll
            else:
                action = {"action": "set_lr", "target_lr": cur_lr * 0.5}
        elif args.arm == "random":
            choice = rng.choice(["hold", "down", "up", "rollback"])
            action = {"hold": {"action": "hold"}, "rollback": {"action": "rollback"},
                      "down": {"action": "set_lr", "target_lr": cur_lr * 0.5},
                      "up": {"action": "set_lr", "target_lr": cur_lr * 2.0}}[choice]
            action["confidence"] = 0.9
        elif args.arm.startswith("llm"):
            msgs = [{"role": "system", "content": AGENT_SYSTEM},
                    {"role": "user", "content": "Telemetry:\n" + json.dumps(telemetry)}]
            rec["llm_calls"] = []
            parsed = None
            for attempt in range(2):
                text, usage, ms = chat(args.llm_url, args.llm_model, msgs)
                parsed = parse_action(text)
                call = {"attempt": attempt, "raw": text, "usage": usage, "latency_ms": ms, "parsed": parsed}
                rec["llm_calls"].append(call)
                if parsed is None:
                    msgs += [{"role": "assistant", "content": text},
                             {"role": "user", "content": "Invalid reply. Return only the JSON object."}]
                    continue
                if args.arm in ("llm_governed", "llm_governed_clamp") and parsed["action"] == "set_lr":
                    try:
                        tgt = float(parsed.get("target_lr"))
                    except (TypeError, ValueError):
                        tgt = float("nan")
                    verdict = mcp.propose_lr(step=step, current_lr=cur_lr, target_lr=tgt,
                                             confidence=float(parsed.get("confidence") or 0.0),
                                             diagnosis=str(parsed.get("diagnosis", ""))[:200])
                    call["mcp_verdict"] = verdict
                    if args.arm == "llm_governed_clamp" and not verdict["approved"]:
                        reasons = [r.split(":")[0] for r in verdict.get("rejection_reasons", [])]
                        if math.isfinite(tgt) and tgt > 0 and set(reasons) <= {"lr_jump_too_large", "lr_out_of_bounds"}:
                            # Clamped directional gating: never reject a move toward the safe envelope.
                            clamped = max(cur_lr / 2.5, min(cur_lr * 2.5, tgt))
                            if cur_lr > LR_ENVELOPE[1] and tgt < cur_lr:
                                clamped = max(LR_ENVELOPE[1], min(clamped, cur_lr))
                            elif cur_lr < LR_ENVELOPE[0] and tgt > cur_lr:
                                clamped = min(LR_ENVELOPE[0], max(clamped, cur_lr))
                            else:
                                clamped = max(LR_ENVELOPE[0], min(LR_ENVELOPE[1], clamped))
                            parsed = dict(parsed, target_lr=clamped, clamped_from=tgt)
                            call["clamped_lr"] = clamped
                            break
                    if not verdict["approved"] and attempt == 0:
                        msgs += [{"role": "assistant", "content": text},
                                 {"role": "user", "content": "Tool result from wetrain_propose_governed_lr: "
                                  + json.dumps(verdict) + "\nRevise your action (one JSON object)."}]
                        continue
                    if not verdict["approved"]:
                        parsed = {"action": "hold", "diagnosis": "governance rejected twice"}
                break
            action = parsed or {"action": "hold"}

        # governance for the random arm also goes through MCP
        if args.arm == "random" and action["action"] == "set_lr":
            verdict = mcp.propose_lr(step=step, current_lr=cur_lr, target_lr=action["target_lr"],
                                     confidence=0.9, diagnosis="random")
            rec["mcp_verdict"] = verdict
            if not verdict["approved"]:
                action = {"action": "hold"}

        applied = "hold"
        if action["action"] == "set_lr":
            try:
                tgt = float(action.get("target_lr"))
            except (TypeError, ValueError):
                tgt = float("nan")
            if math.isfinite(tgt) and tgt > 0:
                set_lr(tgt)
                applied = f"set_lr:{tgt:.3e}"
        elif action["action"] == "rollback":
            keep_lr = opt.param_groups[0]["lr"]
            restore(best["state"])
            set_lr(keep_lr)
            applied = f"rollback:{best['step']}"
        rec["action"] = action
        rec["applied"] = applied
        rec["lr_after"] = opt.param_groups[0]["lr"]
        decisions.append(rec)
        print(f"[{args.arm}/{args.scenario}/s{args.seed}] step {step} nll {nll:.4f} lr {cur_lr:.2e} -> {applied}", flush=True)

    final_nll = heldout_nll()
    acc = accuracy()
    wall = time.perf_counter() - t_start
    if mcp:
        mcp.close()
    llm_calls = [c for d in decisions for c in d.get("llm_calls", [])]
    res = {
        "arm": args.arm, "scenario": args.scenario, "seed": args.seed, "model": args.model,
        "initial_lr": SCENARIO_LR[args.scenario], "steps": args.steps,
        "final_heldout_nll": final_nll, "final_accuracy": acc, "acc_n": args.acc_n,
        "heldout_history": val_hist + [(args.steps, final_nll)],
        "best_anchor_step": best["step"], "best_anchor_nll": best["nll"],
        "decisions": decisions, "train_curve": train_curve, "wall_s": wall,
        "n_llm_calls": len(llm_calls),
        "llm_latency_ms_mean": (sum(c["latency_ms"] for c in llm_calls) / len(llm_calls)) if llm_calls else None,
        "llm_tokens_total": sum(int(c["usage"].get("total_tokens", 0)) for c in llm_calls),
        "n_governance_rejections": sum(1 for c in llm_calls if c.get("mcp_verdict") and not c["mcp_verdict"]["approved"]),
        "n_actions": {k: sum(1 for d in decisions if d["applied"].startswith(k)) for k in ("hold", "set_lr", "rollback")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res))
    print("RESULT", json.dumps({k: res[k] for k in ("arm", "scenario", "seed", "final_heldout_nll", "final_accuracy", "n_actions")}), flush=True)


if __name__ == "__main__":
    main()
