"""Real Lightning accumulation, per-update vetoes and AdamW state parity on CPU."""

from importlib.util import find_spec

import pytest

torch = pytest.importorskip("torch")
if not find_spec("pytorch_lightning") and not find_spec("lightning"):
    pytest.skip("Requires a Lightning Trainer", allow_module_level=True)

from examples import protect_lightning

import wetrain

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize("rollback", [False, True], ids=["skip", "rollback"])
def test_lightning_protection_example(rollback):
    result = protect_lightning.run_rollback() if rollback else protect_lightning.run()
    assert result["framework"] == "lightning"
    assert result["fault_step"] == 2
    for name in ("clean", "baseline", "protected"):
        run = result[name]
        assert run["batches"] == 10
        assert run["global_step"] == 5
        assert run["optimizer_steps"] == (4 if name == "protected" else 5)
        assert run["finite_weights"] is (name != "baseline")
        assert run["finite_optimizer"] is (name != "baseline")

    guard = result["guard"]
    assert (guard["attempts"], guard["committed"]) == (5, 4)
    assert (guard["skipped"], guard["restored"]) == (int(not rollback), int(rollback))
    assert guard["history"][1]["status"] == ("restored" if rollback else "skipped")
    assert [row["learning_rate"] for row in guard["history"][2:]] == pytest.approx([0.05, 0.075, 0.1])


def test_lightning_clean_fit_matches_native_adamw():
    trainer, model, loader = protect_lightning.build_training(inject_fault=False)
    native, reference, batches = protect_lightning.build_training(inject_fault=False)
    native.fit(reference, train_dataloaders=batches)
    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2) as guard:
        trainer.fit(model, train_dataloaders=loader)

    assert guard.attempts == guard.committed == trainer.global_step == native.global_step == 5
    assert guard.skipped == guard.restored == 0
    assert [event["lr_scale"] for event in guard.history] == [1.0] * 5
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trainer.optimizers[0].state_dict(), native.optimizers[0].state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("namespace", ["pytorch_lightning", "lightning.pytorch"])
@pytest.mark.parametrize("rollback", [False, True], ids=["skip", "rollback"])
def test_lightning_protection_preserves_moments_and_detaches(namespace, rollback):
    pl = pytest.importorskip(namespace)
    trainer, model, loader = protect_lightning.build_training(lightning=pl, rollback=rollback)
    original_callbacks = list(trainer.callbacks)
    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback) as guard:
        trainer.fit(model, train_dataloaders=loader)

    guard.detach()
    assert trainer.callbacks == original_callbacks
    assert trainer.global_step == guard.attempts == 5
    assert (guard.committed, guard.skipped, guard.restored) == (4, int(not rollback), int(rollback))
    assert guard.last_committed is True
    history = guard.history
    assert [event["step"] for event in history] == [1, 2, 3, 4, 5]
    fault_status = "restored" if rollback else "skipped"
    assert [event["status"] for event in history] == ["committed", fault_status, "committed", "committed", "committed"]
    if rollback:
        assert 0.0 < history[1]["grad_norm"] < 10.0
    assert [event["lr_scale"] for event in history[2:]] == pytest.approx([0.5, 0.75, 1.0])

    # Every batch has loss (w - 2)**2. Replay only the four accepted updates.
    weight = torch.nn.Parameter(torch.zeros(()))
    reference = torch.optim.AdamW([weight], lr=0.1)
    for scale in (1.0, 0.5, 0.75, 1.0):
        reference.param_groups[0]["lr"] = 0.1 * scale
        reference.zero_grad()
        (weight - 2).square().backward()
        reference.step()

    optimizer = trainer.optimizers[0]
    assert optimizer.state[model.weight]["step"].item() == 4
    torch.testing.assert_close(model.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), reference.state_dict(), rtol=0, atol=0)

    # A finite gradient above the guard limit must reach AdamW after detach.
    model.weight.grad = torch.full_like(model.weight, 20.0)
    optimizer.step()
    assert optimizer.state[model.weight]["step"].item() == 5
    assert guard.attempts == 5
