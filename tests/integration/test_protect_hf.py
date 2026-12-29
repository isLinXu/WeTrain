"""Compare protection with explicit native AdamW decisions on a local BERT."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from examples import protect_hf
from examples._protect_trainer import configure

import wetrain

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize("rollback", [False, True], ids=["pre_step_veto", "post_step_rollback"])
def test_hf_trainer_protect_example(rollback):
    result = protect_hf.run_rollback() if rollback else protect_hf.run()
    assert result["framework"] == "huggingface"
    clean = {"global_step": 5, "optimizer_steps": 5, "finite_weights": True, "finite_optimizer": True}
    assert result["clean"] == clean
    assert result["baseline"] == {**clean, "finite_weights": False, "finite_optimizer": False}
    assert result["protected"] == {**clean, "optimizer_steps": 4}
    guard = result["guard"]
    assert (guard["attempts"], guard["committed"]) == (5, 4)
    assert (guard["skipped"], guard["restored"]) == ((0, 1) if rollback else (1, 0))
    history = guard["history"]
    status = "restored" if rollback else "skipped"
    assert [row["step"] for row in history if row["status"] == status] == [result["fault_step"]] == [2]
    if rollback:
        assert 0 <= history[1]["grad_norm"] <= 10.0
    assert [row["lr_scale"] for row in history[2:]] == pytest.approx([0.5, 0.75, 1.0])
    assert [row["learning_rate"] for row in history[2:]] == pytest.approx([0.0005, 0.00075, 0.001])


def manual_recovery(optimizer):
    """Use the known fault time as an independent reference for this fixture."""
    step = 0

    def before_update(opt, args, kwargs):
        nonlocal step
        step += 1
        if step == 2:
            # AdamW leaves parameters and moments untouched if gradients are absent.
            opt.zero_grad(set_to_none=True)
        if step in (3, 4):
            for group in opt.param_groups:
                group["lr"] *= {3: 0.5, 4: 0.75}[step]

    optimizer.register_step_pre_hook(before_update)


@pytest.mark.parametrize(
    ("inject", "rollback"), [(False, False), (True, False), (True, True)], ids=["clean", "veto", "rollback"]
)
def test_hf_trainer_protect_matches_native_decisions(tmp_path, inject, rollback):
    reference = configure(protect_hf.build_trainer(str(tmp_path / "reference")), inject=False)
    if inject:
        manual_recovery(reference.create_optimizer())
    reference.train()

    trainer = configure(protect_hf.build_trainer(str(tmp_path / "protected")), inject=inject, rollback=rollback)
    callbacks = list(trainer.callback_handler.callbacks)
    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback) as guard:
        trainer.train()
    guard.detach()
    assert trainer.callback_handler.callbacks == callbacks
    assert [row["step"] for row in trainer.state.log_history if "loss" in row] == [4]
    assert trainer.state.global_step == reference.state.global_step == guard.attempts == 5
    assert guard.committed == (4 if inject else 5)
    assert guard.skipped == int(inject and not rollback)
    assert guard.restored == int(rollback)
    assert guard.last_committed
    assert trainer.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
    torch.testing.assert_close(trainer.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trainer.optimizer.state_dict(), reference.optimizer.state_dict(), rtol=0, atol=0)

    # A finite gradient exceeding the old limit must reach AdamW after detach.
    parameter = next(iter(trainer.optimizer.state))
    state = trainer.optimizer.state[parameter]
    previous = int(state["step"])
    parameter.grad = torch.full_like(parameter, 20.0)
    trainer.optimizer.step()
    assert int(state["step"]) == previous + 1
    assert guard.attempts == 5
