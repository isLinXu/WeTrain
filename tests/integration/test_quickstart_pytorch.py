"""True optimizer hooks, including detach, gradient accumulation and replay."""

import json
import math

import pytest

import wetrain
from wetrain.governance import FlightRecorder
from wetrain.governance.control_cli import main

torch = pytest.importorskip("torch")

from examples.quickstart_pytorch import run

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_replay_preserves_native_updates(tmp_path, capsys):
    path = tmp_path / "run.wtflight.jsonl"
    result = run(path)
    assert result == {"framework": "pytorch", "updates": 24, "final_weight": 0.4618, "would_skip": [8]}
    records = FlightRecorder.load(path)
    assert [r.step for r in records] == list(range(1, 25))
    assert all(r.committed and r.learning_rate == 0.1 for r in records)
    html = tmp_path / "report.html"
    assert main(["replay", str(path), "--max-grad-norm", "6", "--html-out", str(html), "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["candidate_first_reject_step"] == 8
    assert report["candidate_reject_count"] == 1
    assert "grad_norm_exceeded" in html.read_text(encoding="utf-8")
    assert records[7].metrics["grad_norm"] == pytest.approx(101.3795, abs=0.001)


def test_optimizer_parity_beyond_default_bridge_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fit(attach):
        weight = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([weight], lr=0.02)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=45, gamma=0.5)
        if attach:
            monitor = wetrain.attach(opt)
            assert wetrain.attach(opt) is monitor
        for _ in range(105):
            opt.zero_grad()
            for _ in range(2):
                (weight - 2).square().mean().backward()
            opt.step()
            scheduler.step()
        if attach:
            assert monitor.steps == monitor.observations == 105
            assert monitor.last_metrics["learning_rate"] == 0.005
            assert monitor.non_finite_steps == 0
            monitor.detach()
        return weight.detach(), opt.state_dict(), scheduler.state_dict()

    expected, reference, scheduler = fit(False)
    actual, observed, state = fit(True)
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(reference, observed, rtol=0, atol=0)
    assert scheduler == state
    assert not list(tmp_path.iterdir())


def test_attach_lifetime_and_nonfinite_gradients(tmp_path):
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.01)
    seen = []
    opt.register_step_post_hook(lambda *_: seen.append(1))
    with pytest.raises(RuntimeError, match="training stopped"):
        with wetrain.attach(opt) as monitor:
            with pytest.raises(ValueError, match="different log_path"):
                wetrain.attach(opt, log_path=tmp_path / "other.jsonl")
            p.grad = torch.tensor([3.0, 4.0])
            opt.step()
            assert monitor.summary()["last_metrics"]["grad_norm"] == 5.0
            p.grad = torch.tensor([float("nan"), 2.0])
            opt.step()
            assert monitor.non_finite_steps == 1
            assert math.isnan(monitor.last_metrics["grad_norm"])
            raise RuntimeError("training stopped")
    monitor.detach()
    opt.step()
    assert monitor.steps == 2 and len(seen) == 3
    with wetrain.attach(opt) as fresh:
        assert fresh.steps == 0


def test_sparse_gradients_and_missing_gradients():
    emb = torch.nn.Embedding(3, 2, sparse=True)
    optimizer = torch.optim.SGD(emb.parameters(), lr=0.1)
    with wetrain.attach(optimizer) as monitor:
        optimizer.step()
        assert "grad_norm" not in monitor.last_metrics
        emb(torch.tensor([1, 1])).sum().backward()
        optimizer.step()
        assert monitor.last_metrics["grad_norm"] == pytest.approx(math.sqrt(8))


def test_bad_targets_and_logs(tmp_path):
    with pytest.raises(TypeError, match="optimizer"):
        wetrain.attach(torch.nn.Linear(1, 1))
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=0.1)
    occupied = tmp_path / "existing.jsonl"
    occupied.write_text("keep me")
    with pytest.raises(FileExistsError, match="fresh"):
        wetrain.attach(opt, log_path=occupied)
    assert occupied.read_text() == "keep me"
    with pytest.raises(ValueError, match="JSONL"):
        wetrain.attach(opt, log_path=tmp_path / "wrong.csv")


def test_stable_half_precision_and_nested_attachment():
    class CustomSGD(torch.optim.SGD):
        __hash__ = None

    param = torch.nn.Parameter(torch.ones(8, dtype=torch.float16))
    opt = CustomSGD([param], lr=1e-5)
    with wetrain.attach(opt) as monitor:
        with wetrain.attach(opt) as same:
            assert monitor is same
        param.grad = torch.full_like(param, 30000)
        opt.step()
        assert monitor.non_finite_steps == 0
        assert monitor.last_metrics["grad_norm"] == pytest.approx(math.sqrt(8) * 30000)


def test_log_errors_do_not_look_like_failed_updates(tmp_path):
    param = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.SGD([param], lr=0.1)
    other = torch.optim.SGD([param], lr=0.1)
    path = tmp_path / "logs" / "run.jsonl"
    with wetrain.attach(opt, log_path=path) as monitor:
        with pytest.raises(FileExistsError):
            wetrain.attach(other, log_path=path)
        with pytest.raises(OSError):
            wetrain.attach(other, log_path=path / "invalid.jsonl")
        path.write_text("external writer")
        param.grad = torch.ones_like(param)
        with pytest.warns(RuntimeWarning, match="stopped recording"):
            opt.step()
        opt.step()
        assert monitor.steps == 2
        assert monitor.recording_error
        assert path.read_text() == "external writer"
        assert param.item() == pytest.approx(0.8)
