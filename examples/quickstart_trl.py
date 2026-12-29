"""Run two TRL SFTTrainer updates on CPU with a local tokenizer and random GPT-2.

On Python 3.11+, install with ``python -m pip install -e ".[trl]"``, then run ``python examples/quickstart_trl.py``.
No model or dataset downloads are needed.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import wetrain

if TYPE_CHECKING:
    from trl import SFTTrainer


def build_trainer(output_dir: str) -> SFTTrainer:
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(7)
    vocab = {word: i for i, word in enumerate("[PAD] [EOS] [UNK] the sky is blue sea green".split())}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    dataset = Dataset.from_dict({"text": ["the sky is blue", "the sea is green"] * 2})
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_layer=1,
        n_head=1,
        n_embd=16,
        n_positions=16,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    args = SFTConfig(
        output_dir=output_dir,
        max_steps=2,
        per_device_train_batch_size=2,
        max_length=16,
        learning_rate=0.001,
        lr_scheduler_type="linear",
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        disable_tqdm=True,
        use_cpu=True,
        bf16=False,
        fp16=False,
        dataloader_pin_memory=False,
    )
    return SFTTrainer(model=GPT2LMHeadModel(config), args=args, train_dataset=dataset, processing_class=tokenizer)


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
