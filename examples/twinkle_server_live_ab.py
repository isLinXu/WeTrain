#!/usr/bin/env python3
"""Live Tinker/Twinkle-Protocol Client-Server Matched A/B Verification.

Uses the **official ``tinker==0.16.1`` SDK** (``tinker.ServiceClient``,
``TrainingClient``, ``types.Datum``, ``types.AdamParams``) — the exact client
protocol used by ModelScope ``Twinkle`` — to run a matched A/B comparison:

- **Arm A (Bare Twinkle/Tinker Client)**: calls ``forward_backward`` ->
  ``optim_step`` directly.
- **Arm B (WeTrain Governed ``TwinkleControlAdapter``)**: calls
  ``adapter.run_governed_step(training_client, data, "cross_entropy", step=...)``,
  intercepting toxic updates before ``optim_step``, invoking real HTTP
  ``load_state`` to restore the Ping-Pong safe anchor, and dynamically lowering
  ``tinker.types.AdamParams(learning_rate=...)``.

Two execution modes:
1. **Remote Twinkle Server**:
   ``PYTHONPATH=src python examples/twinkle_server_live_ab.py --base-url http://host:8000 --api-key $TWINKLE_API_KEY --base-model Qwen/Qwen3-8B``
2. **Local Tinker/Twinkle-Protocol HTTP Server (default)**:
   Boots a real FastAPI + Uvicorn ``/api/v1/*`` HTTP server backed by real
   ``HuggingFaceTB/SmolLM2-135M`` (135M PyTorch Transformer + LoRA adapters)
   on local CPU/MPS so the entire HTTP + ``tinker.ServiceClient`` + real LLM
   gradient + ``save_state`` / ``load_state`` loop runs end-to-end without CUDA.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import tempfile
import threading
import time
import uuid
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from tinker import ServiceClient, types
from transformers import AutoModelForCausalLM, AutoTokenizer

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import build_twinkle_adapter

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"

TRAIN_TEXTS = [
    "Question: What is 17 + 28? Answer: 17 + 28 = 45.",
    "Question: What is 9 * 12? Answer: 9 * 12 = 108.",
    "Question: Solve 3x = 27. Answer: x = 27 / 3 = 9.",
    "Question: What is 144 / 12? Answer: 144 / 12 = 12.",
]

EVAL_TEXTS = [
    "Question: What is 15 + 26? Answer: 15 + 26 = 41.",
    "Question: What is 8 * 11? Answer: 8 * 11 = 88.",
]


class _LoRALinear(nn.Module):
    """Minimal real rank-r LoRA wrapper over a frozen ``nn.Linear``."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def _inject_lora_last_layers(model: nn.Module, *, rank: int = 8, num_layers: int = 4) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    layers = getattr(getattr(model, "model", None), "layers", [])
    for layer in layers[-num_layers:]:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj_name in ("q_proj", "v_proj"):
            proj = getattr(attn, proj_name, None)
            if isinstance(proj, nn.Linear):
                setattr(attn, proj_name, _LoRALinear(proj, rank=rank))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def _load_trainable_state_dict(model: nn.Module, snap: dict[str, torch.Tensor], device: torch.device) -> None:
    own = model.state_dict()
    for k, v in snap.items():
        if k in own:
            own[k].copy_(v.to(device))


class _LocalTwinkleEngine:
    """In-process real PyTorch SmolLM2-135M LoRA engine behind Tinker/Twinkle HTTP routes."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._base_model_template = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        self.models: dict[str, dict[str, Any]] = {}
        self.futures: dict[str, Any] = {}
        self.checkpoints: dict[str, dict[str, torch.Tensor]] = {}

    def create_model(self, *, rank: int = 8, seed: int = 42) -> tuple[str, int]:
        torch.manual_seed(seed)
        model = copy.deepcopy(self._base_model_template)
        trainable_params = _inject_lora_last_layers(model, rank=rank, num_layers=4)
        model.to(self.device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
        mid = f"twinkle-local-{uuid.uuid4().hex[:8]}"
        self.models[mid] = {
            "model": model,
            "optimizer": opt,
            "trainable_params": trainable_params,
            "optim_steps": 0,
        }
        return mid, trainable_params

    def forward_backward(self, model_id: str, data: list[dict[str, Any]], *, compute_grads: bool = True) -> dict[str, Any]:
        entry = self.models[model_id]
        model: nn.Module = entry["model"]
        opt: torch.optim.Optimizer = entry["optimizer"]
        if compute_grads:
            opt.zero_grad(set_to_none=True)

        input_rows: list[list[int]] = []
        target_rows: list[list[int]] = []
        for item in data:
            chunks = item["model_input"]["chunks"]
            tokens = list(chunks[0]["tokens"])
            targets = list(item["loss_fn_inputs"]["target_tokens"]["data"])
            input_rows.append(tokens)
            target_rows.append(targets)

        x = torch.tensor(input_rows, dtype=torch.long, device=self.device)
        y = torch.tensor(target_rows, dtype=torch.long, device=self.device)

        if compute_grads:
            model.train()
            logits = model(input_ids=x).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            sq = 0.0
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    sq += float(torch.sum(p.grad.detach().float() ** 2).item())
            gnorm = sq**0.5
        else:
            model.eval()
            with torch.no_grad():
                logits = model(input_ids=x).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            gnorm = 0.0

        return {
            "loss_fn_output_type": "scalar",
            "loss_fn_outputs": [{} for _ in data],
            "metrics": {
                "loss:mean": float(loss.item()),
                "grad_norm:max": float(gnorm),
            },
        }

    def optim_step(self, model_id: str, adam_params: dict[str, Any]) -> dict[str, Any]:
        entry = self.models[model_id]
        opt: torch.optim.Optimizer = entry["optimizer"]
        lr = float(adam_params.get("learning_rate", 1e-4))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        entry["optim_steps"] += 1
        return {"metrics": {"optim/step": float(entry["optim_steps"]), "optim/lr": lr}}

    def save_weights(self, model_id: str, path_name: str) -> str:
        entry = self.models[model_id]
        uri = f"twinkle://local/{model_id}/{path_name}"
        self.checkpoints[uri] = _trainable_state_dict(entry["model"])
        return uri

    def load_weights(self, model_id: str, path: str) -> str:
        entry = self.models[model_id]
        snap = self.checkpoints[path]
        _load_trainable_state_dict(entry["model"], snap, self.device)
        entry["optimizer"].zero_grad(set_to_none=True)
        return path


def _start_local_twinkle_http_server(engine: _LocalTwinkleEngine) -> tuple[str, Any]:
    import uvicorn

    app = FastAPI(title="Local Tinker/Twinkle-Protocol Server")

    def _enqueue(model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        engine.futures[req_id] = payload
        return {"request_id": req_id, "model_id": model_id}

    @app.get("/api/v1/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/get_server_capabilities")
    def capabilities() -> dict[str, Any]:
        return {"supported_models": [{"model_name": engine.model_id}]}

    @app.post("/api/v1/telemetry")
    def telemetry(body: dict[str, Any] | None = None) -> dict[str, str]:
        del body
        return {"status": "accepted"}

    @app.post("/api/v1/create_session")
    def create_session(body: dict[str, Any] | None = None) -> dict[str, Any]:
        del body
        return {"type": "create_session", "session_id": f"sess-{uuid.uuid4().hex[:8]}"}

    @app.post("/api/v1/session_heartbeat")
    def heartbeat(body: dict[str, Any] | None = None) -> dict[str, Any]:
        del body
        return {"type": "session_heartbeat"}

    @app.post("/api/v1/create_model")
    def create_model(body: dict[str, Any]) -> dict[str, Any]:
        lora_cfg = body.get("lora_config") or {}
        rank = int(lora_cfg.get("rank", 8))
        seed = int(lora_cfg.get("seed") or 42)
        mid, _ = engine.create_model(rank=rank, seed=seed)
        return _enqueue(mid, {"model_id": mid, "type": "create_model"})

    @app.post("/api/v1/forward")
    def forward(body: dict[str, Any]) -> dict[str, Any]:
        mid = str(body["model_id"])
        out = engine.forward_backward(mid, body["forward_input"]["data"], compute_grads=False)
        return _enqueue(mid, out)

    @app.post("/api/v1/forward_backward")
    def forward_backward(body: dict[str, Any]) -> dict[str, Any]:
        mid = str(body["model_id"])
        fb_in = body.get("forward_backward_input") or body.get("forward_input") or {}
        out = engine.forward_backward(mid, fb_in["data"], compute_grads=True)
        return _enqueue(mid, out)

    @app.post("/api/v1/optim_step")
    def optim_step(body: dict[str, Any]) -> dict[str, Any]:
        mid = str(body["model_id"])
        out = engine.optim_step(mid, body.get("adam_params") or {})
        return _enqueue(mid, out)

    @app.post("/api/v1/save_weights")
    def save_weights(body: dict[str, Any]) -> dict[str, Any]:
        mid = str(body["model_id"])
        path = engine.save_weights(mid, str(body.get("path", "anchor")))
        return _enqueue(mid, {"path": path, "type": "save_weights"})

    @app.post("/api/v1/load_weights")
    def load_weights(body: dict[str, Any]) -> dict[str, Any]:
        mid = str(body["model_id"])
        path = engine.load_weights(mid, str(body["path"]))
        return _enqueue(mid, {"path": path, "type": "load_weights"})

    @app.post("/api/v1/retrieve_future")
    def retrieve_future(body: dict[str, Any]) -> dict[str, Any]:
        req_id = str(body["request_id"])
        return engine.futures[req_id]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server


def _make_datums(tokenizer: Any, texts: list[str], *, corrupt_targets: bool = False, max_len: int = 28) -> list[types.Datum]:
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    gen = torch.Generator().manual_seed(2026)
    datums: list[types.Datum] = []
    for t in texts:
        ids = tokenizer.encode(t)[:max_len]
        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))
        inp = ids[:-1]
        if corrupt_targets:
            tgt = torch.randint(0, tokenizer.vocab_size, (len(inp),), generator=gen).tolist()
        else:
            tgt = ids[1:]
        datums.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(inp),
                loss_fn_inputs={
                    "target_tokens": types.TensorData(data=tgt, dtype="int64", shape=[len(tgt)]),
                },
            )
        )
    return datums


def _run_arm(
    *,
    base_url: str,
    api_key: str,
    base_model: str,
    tokenizer: Any,
    governed: bool,
    steps: int = 10,
    spike_start: int = 5,
    spike_end: int = 7,
) -> dict[str, Any]:
    t0 = perf_counter()
    service = ServiceClient(base_url=base_url, api_key=api_key)
    client = service.create_lora_training_client(base_model=base_model, rank=8, seed=42)

    clean_data = _make_datums(tokenizer, TRAIN_TEXTS, corrupt_targets=False)
    corrupt_data = _make_datums(tokenizer, TRAIN_TEXTS, corrupt_targets=True)
    eval_data = _make_datums(tokenizer, EVAL_TEXTS, corrupt_targets=False)

    init_eval_loss = float(client.forward(eval_data, "cross_entropy").result().metrics["loss:mean"])
    init_lr = 3e-3
    blocked_steps: list[int] = []
    lr_trace: list[float] = []
    rollbacks = 0
    post_spike_eval_loss: float | None = None

    with tempfile.TemporaryDirectory(prefix="wetrain_twinkle_live_") as tmp:
        gate = PreCommitGate(
            PreCommitGatePolicy(
                max_loss_ratio=2.2,
                loss_metric="loss",
                max_grad_norm=50.0,
                grad_norm_metric="grad_norm",
                anchor_interval_steps=1,
            )
        )
        init_anchor = client.save_state("init-anchor").result().path
        gate.record_anchor(step=0, path=init_anchor)

        adapter = None
        if governed:
            exp = (
                Experiment("twinkle-live-ab", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model(base_model)
                .optimizer("adamw", learning_rate=init_lr)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps + 5)
                .interventions(
                    InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=1e-3, max_lr=init_lr)
                )
                .agent(KLDivergenceGuard(max_kl=5.0, metric="loss", reduce_factor=0.5, min_lr=1e-3, cooldown_steps=0))
            )
            adapter = build_twinkle_adapter(exp.bridge(), learning_rate=init_lr, pre_commit_gate=gate)

        for step in range(1, steps + 1):
            batch = corrupt_data if (spike_start <= step <= spike_end) else clean_data
            if governed and adapter is not None:
                out = adapter.run_governed_step(
                    client,
                    batch,
                    "cross_entropy",
                    step=step,
                    adam_params_cls=types.AdamParams,
                )
                if not out["committed"]:
                    blocked_steps.append(step)
                if out["rolled_back"]:
                    rollbacks += 1
                lr_trace.append(round(float(out["learning_rate"]), 6))
            else:
                client.forward_backward(batch, "cross_entropy").result()
                client.optim_step(types.AdamParams(learning_rate=init_lr)).result()
                lr_trace.append(init_lr)
            if step == spike_end:
                post_spike_eval_loss = float(client.forward(eval_data, "cross_entropy").result().metrics["loss:mean"])

        if adapter is not None:
            adapter.finish()

    final_eval_loss = float(client.forward(eval_data, "cross_entropy").result().metrics["loss:mean"])
    return {
        "arm": "wetrain_twinkle_governed" if governed else "bare_twinkle_client",
        "base_model": base_model,
        "init_eval_loss": round(init_eval_loss, 4),
        "post_spike_eval_loss": round(post_spike_eval_loss or final_eval_loss, 4),
        "final_eval_loss": round(final_eval_loss, 4),
        "blocked_steps": blocked_steps,
        "rollbacks": rollbacks,
        "lr_trace": lr_trace,
        "duration_s": round(perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Tinker/Twinkle-Protocol Matched A/B Verification")
    parser.add_argument("--base-url", default=os.environ.get("TWINKLE_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("TWINKLE_API_KEY", "tml-local-dev-key"))
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    server = None
    if args.base_url:
        base_url = args.base_url
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        server_mode = "remote_twinkle_server"
        device_label = "remote"
        trainable_params = None
    else:
        engine = _LocalTwinkleEngine(args.base_model)
        base_url, server = _start_local_twinkle_http_server(engine)
        tokenizer = engine.tokenizer
        server_mode = "local_tinker_twinkle_http_server"
        device_label = str(engine.device)
        trainable_params = None

    try:
        bare = _run_arm(
            base_url=base_url,
            api_key=args.api_key,
            base_model=args.base_model,
            tokenizer=tokenizer,
            governed=False,
        )
        gov = _run_arm(
            base_url=base_url,
            api_key=args.api_key,
            base_model=args.base_model,
            tokenizer=tokenizer,
            governed=True,
        )
        delta_pct = ((gov["final_eval_loss"] - bare["final_eval_loss"]) / max(1e-9, bare["final_eval_loss"])) * 100.0
        print(
            json.dumps(
                {
                    "server_mode": server_mode,
                    "device": device_label,
                    "tinker_sdk_version": "0.16.1",
                    "trainable_params": trainable_params,
                    "bare": bare,
                    "wetrain": gov,
                    "final_eval_loss_delta_pct": round(delta_pct, 2),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        if server is not None:
            server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
