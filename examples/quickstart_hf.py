"""Run three native Hugging Face Trainer updates on a tiny, randomly initialized BERT.

Install with ``python -m pip install -e ".[huggingface]"``, then run ``python examples/quickstart_hf.py``.
The examples are generated locally. No model, tokenizer or dataset is downloaded.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import wetrain

if TYPE_CHECKING:
    from transformers import Trainer


def build_trainer(output_dir: str, logging_steps: int = 1) -> Trainer:
    from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments, set_seed

    set_seed(42)
    config = BertConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
    )
    data = [{"input_ids": [1, i + 2, 10], "attention_mask": [1, 1, 1], "labels": i % 2} for i in range(8)]
    args = TrainingArguments(
        output_dir=output_dir,
        use_cpu=True,
        max_steps=3,
        per_device_train_batch_size=2,
        learning_rate=0.001,
        logging_steps=logging_steps,
        save_strategy="no",
        report_to=[],
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )
    return Trainer(model=BertForSequenceClassification(config), args=args, train_dataset=data)


def run() -> dict[str, str | int | float]:
    with TemporaryDirectory() as output_dir:
        trainer = build_trainer(output_dir)
        with wetrain.attach(trainer) as monitor:
            trainer.train()
            return {
                "framework": monitor.framework,
                "updates": monitor.steps,
                "last_loss": monitor.last_metrics["loss"],
            }


if __name__ == "__main__":
    print(run())
