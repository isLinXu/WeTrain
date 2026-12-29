"""Exercise the pre-update guard inside TRL's real offline SFTTrainer."""

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")
transformers = pytest.importorskip("transformers")

from examples import protect_trl
from examples._protect_trainer import configure

import wetrain

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize("rollback", [False, True], ids=["pre_step_veto", "post_step_rollback"])
def test_trl_protect_example(rollback):
    result = protect_trl.run_rollback() if rollback else protect_trl.run()
    assert result["framework"] == "trl"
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


@pytest.mark.parametrize("rollback", [False, True], ids=["veto", "rollback"])
def test_trl_protect_preserves_moments_before_first_log(tmp_path, rollback):
    snapshots = []

    class Capture(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, model, optimizer, **kwargs):
            if state.global_step <= 2:
                snapshots.append(deepcopy((model.state_dict(), optimizer.state_dict()["state"])))

    trainer = configure(protect_trl.build_trainer(str(tmp_path)), inject=True, rollback=rollback)
    trainer.add_callback(Capture())
    callbacks = list(trainer.callback_handler.callbacks)
    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback) as guard:
        trainer.train()
    assert trainer.callback_handler.callbacks == callbacks
    assert [row["step"] for row in trainer.state.log_history if "loss" in row] == [4]
    assert trainer.state.global_step == trainer.lr_scheduler.last_epoch == guard.attempts == 5
    assert guard.committed == 4
    assert (guard.skipped, guard.restored) == ((0, 1) if rollback else (1, 0))
    assert guard.last_committed
    assert len(snapshots) == 2
    torch.testing.assert_close(snapshots[0], snapshots[1], rtol=0, atol=0)
    assert all(int(state["step"]) == 4 for state in trainer.optimizer.state.values())
    assert all(group["lr"] == trainer.args.learning_rate for group in trainer.optimizer.param_groups)


def test_trl_protect_preserves_clean_native_training(tmp_path):
    reference = configure(protect_trl.build_trainer(str(tmp_path / "reference")), inject=False)
    reference.train()
    trainer = configure(protect_trl.build_trainer(str(tmp_path / "protected")), inject=False)
    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2) as guard:
        trainer.train()
    assert guard.committed == guard.attempts == trainer.state.global_step == 5
    assert guard.skipped == guard.restored == 0
    assert trainer.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
    torch.testing.assert_close(trainer.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trainer.optimizer.state_dict(), reference.optimizer.state_dict(), rtol=0, atol=0)
