"""Hardening & real-runtime integration tests for Production Foundation Batch 1 + Batch 2:

1. Real multi-process ``torch.distributed`` (Gloo, world_size=2) consensus test
   for ``DistributedPreCommitBarrier`` + ``TorchDistributedBackend``.
2. Real loopback ``127.0.0.1`` HTTP server test for ``AlertWebhookSink``
   (Lark UTF-8, Slack, Generic JSON, and HTTP 500 error isolation).
3. Full 5-component end-to-end closed-loop integration test.
4. Full 14-framework ``auto_attach`` dispatch & error-branch coverage.
5. Edge cases & negative-input guards for ``AnchorLifecycleManager`` and
   ``ComputeBudgetGovernor``.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    AlertWebhookSink,
    AnchorLifecycleManager,
    ComputeBudgetGovernor,
    ComputeBudgetPolicy,
    ControlPlaneEvent,
    DistributedPreCommitBarrier,
    JSONLTelemetrySink,
    PreCommitGate,
    PreCommitGatePolicy,
    TelemetryRouter,
    TorchDistributedBackend,
)
from wetrain.integrations import SUPPORTED_FRAMEWORKS, auto_attach


def _gloo_worker(rank: int, world_size: int, init_method: str, out_dir: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=world_size)
    try:
        gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
        gate.record_anchor(step=0, path="gloo://anchor-0")
        barrier = DistributedPreCommitBarrier(gate, backend=TorchDistributedBackend())

        # Step 1: both ranks healthy
        m1 = {"loss": 2.0 + 0.2 * rank, "grad_norm": 0.8 + 0.5 * rank, "reward": 0.4 + 0.2 * rank}
        d1 = barrier.evaluate_synchronized(step=1, local_metrics=m1)

        # Step 2: ONLY rank 1 hits NaN loss
        m2 = {"loss": float("nan") if rank == 1 else 1.8, "grad_norm": 0.9}
        d2 = barrier.evaluate_synchronized(step=2, local_metrics=m2, proposed_new_lr=5e-5 if rank == 0 else None)

        # Step 3: ONLY rank 1 spikes grad_norm=30.0
        m3 = {"loss": 1.9, "grad_norm": 30.0 if rank == 1 else 0.7}
        d3 = barrier.evaluate_synchronized(step=3, local_metrics=m3, proposed_new_lr=2.5e-5 if rank == 0 else None)

        payload = {
            "rank": rank,
            "world_size": barrier.world_size,
            "steps": [d1.to_dict(), d2.to_dict(), d3.to_dict()],
        }
        (Path(out_dir) / f"rank_{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_real_torch_distributed_gloo_two_process_consensus(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.multiprocessing as mp

    init_method = (tmp_path / "gloo_rendezvous").as_uri()
    mp.spawn(_gloo_worker, args=(2, init_method, str(tmp_path)), nprocs=2, join=True)

    r0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))

    assert r0["world_size"] == 2 and r1["world_size"] == 2
    # Rank 0 and Rank 1 MUST receive byte-for-byte identical cluster decisions on every step
    assert r0["steps"] == r1["steps"]

    s1, s2, s3 = r0["steps"]
    assert s1["commit"] is True and s1["should_rollback"] is False
    assert abs(s1["aggregated_metrics"]["grad_norm"] - 1.3) < 1e-9  # max(0.8, 1.3)
    assert abs(s1["aggregated_metrics"]["reward"] - 0.5) < 1e-9  # mean(0.4, 0.6)

    assert s2["commit"] is False and s2["should_rollback"] is True
    assert s2["any_rank_non_finite"] is True and s2["failing_ranks"] == [1]
    assert s2["safe_anchor_path"] == "gloo://anchor-0"
    assert s2["new_lr"] == 5e-5

    assert s3["commit"] is False and s3["should_rollback"] is True
    assert s3["aggregated_metrics"]["grad_norm"] == 30.0
    assert s3["new_lr"] == 2.5e-5
    del torch


def test_real_loopback_http_webhook_lark_slack_generic_and_500_isolation(tmp_path: Path) -> None:
    received: list[dict[str, Any]] = []
    fail_mode = [False]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            received.append(
                {
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type", ""),
                    "body": json.loads(raw),
                }
            )
            if fail_mode[0]:
                self.send_response(500)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        jsonl_sink = JSONLTelemetrySink(tmp_path / "http_test.jsonl")

        # 1. Lark UTF-8 Chinese message
        lark_sink = AlertWebhookSink(f"{base_url}/lark", provider="lark", min_severity="warning", cooldown_seconds=0.0)
        slack_sink = AlertWebhookSink(
            f"{base_url}/slack", provider="slack", min_severity="warning", cooldown_seconds=0.0
        )
        generic_sink = AlertWebhookSink(
            f"{base_url}/generic", provider="generic", min_severity="warning", cooldown_seconds=0.0
        )

        router = TelemetryRouter([jsonl_sink, lark_sink, slack_sink, generic_sink])
        ev = ControlPlaneEvent(
            event_type="pre_commit_reject",
            step=7,
            severity="critical",
            message="检测到 KL 尖峰，已阻断更新并回滚安全锚点",
            metrics={"kl": 9.5},
        )
        delivered = router.emit(ev)
        assert delivered == 4 and not router.errors
        assert len(received) == 3

        by_path = {item["path"]: item for item in received}
        assert "application/json" in by_path["/lark"]["content_type"]
        assert by_path["/lark"]["body"]["msg_type"] == "text"
        assert "检测到 KL 尖峰" in by_path["/lark"]["body"]["content"]["text"]
        assert "pre_commit_reject" in by_path["/slack"]["body"]["text"]
        assert by_path["/generic"]["body"]["step"] == 7

        # 2. HTTP 500 error must be isolated by TelemetryRouter while JSONL still succeeds
        fail_mode[0] = True
        delivered_err = router.emit(
            ControlPlaneEvent(event_type="budget_halt", step=8, severity="critical", message="budget cap")
        )
        assert delivered_err == 1  # jsonl_sink succeeded
        assert len(router.errors) == 3  # 3 webhook HTTP 500s isolated cleanly
    finally:
        server.shutdown()
        server.server_close()


def test_five_component_end_to_end_closed_loop(tmp_path: Path) -> None:
    class _SimOpt:
        def __init__(self, lr: float = 2e-4) -> None:
            self.param_groups = [{"lr": lr}]

    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    anchors = AnchorLifecycleManager(
        tmp_path / "anchors",
        keep_ping_pong=2,
        keep_top_k=1,
        metric_mode="min",
        pre_commit_gate=gate,
    )
    budget = ComputeBudgetGovernor(
        ComputeBudgetPolicy(max_total_tokens=10_000, soft_ratio=0.70, throttle_group_size_scale=0.5)
    )
    alerts: list[dict[str, Any]] = []
    router = TelemetryRouter(
        [
            JSONLTelemetrySink(tmp_path / "closed_loop.jsonl"),
            AlertWebhookSink(
                "https://hooks.example.test/lark",
                provider="lark",
                min_severity="warning",
                cooldown_seconds=0.0,
                transport=lambda url, body, timeout: (alerts.append(dict(body)), 200)[1],
            ),
        ]
    )

    exp = (
        Experiment("closed-loop", artifact_dir=tmp_path / "exp", enable_checkpoints=False)
        .model("sim-llm")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
        .agent(KLDivergenceGuard(max_kl=5.0, metric="grad_norm", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
    )
    opt = _SimOpt(lr=2e-4)
    adapter = auto_attach(exp.bridge(), target=opt, framework="megatron", pre_commit_gate=gate)

    # Step 1 & 2: healthy steps + anchor registration
    for s, loss_val in ((1, 2.4), (2, 1.8)):
        ckpt = tmp_path / f"ckpt_{s}.pt"
        ckpt.write_bytes(f"weights-{s}".encode())
        anchors.register_anchor(step=s, path=ckpt, metric_name="loss", metric_value=loss_val)
        dec = DistributedPreCommitBarrier.evaluate_group_offline(
            gate,
            step=s,
            per_rank_metrics=[{"loss": loss_val, "grad_norm": 0.8}, {"loss": loss_val, "grad_norm": 0.9}],
        )
        assert all(d.commit for d in dec)
        adapter.report_megatron_iteration({"lm loss": loss_val, "grad-norm": 0.9}, iteration=s)
        b = budget.record_step(step=s, tokens=2_500, effective_samples=8)
        assert b.level == "ok"

    # Step 3: rank 1 spikes grad_norm=40 -> unanimous reject, verify anchor SHA-256, alert Lark, reduce LR
    dec3 = DistributedPreCommitBarrier.evaluate_group_offline(
        gate,
        step=3,
        per_rank_metrics=[{"loss": 1.9, "grad_norm": 0.8}, {"loss": 15.0, "grad_norm": 40.0}],
    )
    assert all(not d.commit and d.should_rollback for d in dec3)
    latest_rec = anchors.records[-1]
    ok_sha, _ = anchors.verify_anchor(latest_rec.anchor_id)
    assert ok_sha is True
    router.emit(
        ControlPlaneEvent(
            event_type="pre_commit_reject",
            step=3,
            severity="critical",
            message=f"Rolled back to verified anchor {latest_rec.path}",
            metrics={"grad_norm": 40.0},
        )
    )
    adapter.report_megatron_iteration({"lm loss": 15.0, "grad-norm": 40.0}, iteration=3)
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12

    # Step 4: soft budget throttle (7,500 / 10,000)
    b4 = budget.record_step(step=4, tokens=2_500, effective_samples=8)
    assert b4.level == "throttle" and b4.recommended_group_size_scale == 0.5

    # Step 5: hard budget halt (10,500 / 10,000) -> save protected final anchor
    b5 = budget.record_step(step=5, tokens=3_000, effective_samples=8)
    assert b5.level == "halt" and b5.should_stop and b5.require_final_anchor
    final_ckpt = tmp_path / "ckpt_final.pt"
    final_ckpt.write_bytes(b"final-safe-weights")
    final_rec = anchors.register_anchor(step=5, path=final_ckpt, role="final")
    assert final_rec.anchor_id in anchors.protected_anchor_ids()
    assert final_ckpt.exists()
    assert len(alerts) == 1
    adapter.finish()


def test_auto_attach_all_14_frameworks_and_unknown_error(tmp_path: Path) -> None:
    class _Opt:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 1e-4}]

    for fw in SUPPORTED_FRAMEWORKS:
        exp = Experiment(f"aa-{fw}", artifact_dir=tmp_path / fw, enable_checkpoints=False).model("sim")
        ad = auto_attach(exp.bridge(), target=_Opt(), framework=fw)
        assert ad is not None
        if hasattr(ad, "finish"):
            ad.finish()

    exp_err = Experiment("aa-err", artifact_dir=tmp_path / "err", enable_checkpoints=False).model("sim")
    with pytest.raises(ValueError, match="Unsupported framework"):
        auto_attach(exp_err.bridge(), framework="nonexistent_framework")
    exp_err.bridge().finish()


def test_anchor_and_budget_edge_cases_and_validation(tmp_path: Path) -> None:
    # Remote URI anchor + single-file anchor + metric_mode="min" + verify missing/unknown
    mgr = AnchorLifecycleManager(tmp_path / "meta", keep_ping_pong=1, keep_top_k=1, metric_mode="min")
    remote_rec = mgr.register_anchor(step=1, path="trio://run/weights/anchor-1", metric_name="loss", metric_value=0.5)
    ok_r, msg_r = mgr.verify_anchor(remote_rec.anchor_id)
    assert ok_r and "remote anchor" in msg_r

    f1 = tmp_path / "a1.pt"
    f1.write_bytes(b"v1")
    r1 = mgr.register_anchor(step=2, path=f1, metric_name="loss", metric_value=0.2)  # best (min=0.2)
    f2 = tmp_path / "a2.pt"
    f2.write_bytes(b"v2")
    r2 = mgr.register_anchor(step=3, path=f2, metric_name="loss", metric_value=0.9)  # latest ping-pong
    assert f1.exists() and f2.exists()  # r1 kept by top-1 min, r2 kept by latest ping-pong
    assert mgr.verify_anchor("does_not_exist")[0] is False
    f2.unlink()
    assert mgr.verify_anchor(r2.anchor_id)[0] is False
    assert r1.anchor_id in mgr.protected_anchor_ids()

    # Budget validation & gpu_hours / rollouts caps
    with pytest.raises(ValueError):
        ComputeBudgetPolicy(max_gpu_hours=0.0)
    with pytest.raises(ValueError):
        ComputeBudgetPolicy(soft_ratio=1.0)
    gov_hours = ComputeBudgetGovernor(ComputeBudgetPolicy(max_gpu_hours=0.5, max_total_rollouts=100, num_gpus=4))
    with pytest.raises(ValueError):
        gov_hours.record_step(step=1, tokens=-1)
    # 4 GPUs * 600s = 2400 GPU-sec = 0.6667 GPU-hours > 0.5 -> halt
    dh = gov_hours.record_step(step=1, rollouts=20, step_duration_seconds=600.0)
    assert dh.level == "halt" and any("gpu_hours_hard_budget_exceeded" in r for r in dh.reasons)
