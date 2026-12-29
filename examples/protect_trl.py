"""Compare clean, corrupted and protected TRL SFTTrainer runs on a tiny GPT-2.

Run ``python examples/protect_trl.py`` with the trl extra installed.
The CPU example uses a local tokenizer, dataset and randomly initialized weights.

For an existing trainer, wrap its native train call as in _protect_trainer.py.

    with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2) as guard:
        trainer.train()
    print(guard.summary())
"""

if __package__:
    from ._protect_trainer import compare, display
    from .quickstart_trl import build_trainer
else:
    from _protect_trainer import compare, display
    from quickstart_trl import build_trainer


def run() -> dict:
    """Inject a NaN gradient before the second optimizer update."""
    return compare(build_trainer)


def run_rollback() -> dict:
    """Corrupt AdamW's first moment after the second optimizer update."""
    return compare(build_trainer, rollback=True)


if __name__ == "__main__":
    display(run())
    print()
    display(run_rollback(), "Inf in AdamW exp_avg (rollback=True for protected)")
