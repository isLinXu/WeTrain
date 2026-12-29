# Hugging Face Trainer data-weight control evidence (2026-11-15)

This note records a real Hugging Face `Trainer` run using a custom live sampler
and WeTrain's governed `DataWeightsBinding` through
`build_hf_trainer_callback`.

## Environment and scope

- Python 3.12.14
- PyTorch 2.6.0+cu124, CPU execution
- Transformers 5.19.0 and Accelerate 1.15.0
- Eight synthetic examples divided into `easy` and `hard` sources
- A custom `Trainer._get_train_sampler` override reads source weights during
  sampling; `dataloader_num_workers=0`
- Three native updates, deterministic one-hot source weights

This checks control wiring and consumption, not model quality or a built-in HF
data-weight feature. HF `Trainer` does not define named source weights; the
framework user supplies the sampler that consumes them.

## Result

The test compares four runs from the same model, optimizer, seed, and data:

| Run | Consumed source sequence | Result |
| --- | --- | --- |
| Native baseline | `easy, easy, easy` | Reference |
| WeTrain observe-only | `easy, easy, easy` | Model, optimizer, losses and controls match baseline |
| Manual native change at step 1 | `easy, easy, hard` | Controlled reference |
| WeTrain Agent change at step 1 | `easy, easy, hard` | Model, optimizer, losses and sampled controls match manual reference |

The evidence uses the shared `assert_backend_update_contract` helper, which
compares consumed controls and per-update training evidence in addition to the
final model and optimizer state.

## Prefetch boundary

Accelerate's `DataLoaderShard` reads one batch ahead to detect the end of the
loader. A write made by the `on_log` callback after native step 1 therefore
does not change the already-prefetched second batch. The updated weights are
first consumed by the third batch. This is an observed version-specific
boundary, not a guarantee for all Transformers/Accelerate releases. The test
locks the behavior for this environment and checks source consumption rather
than treating a successful readback as proof of sampling effect.

Run the check with:

```bash
PYTHONPATH=src python -m pytest -q tests/integration/test_hf_trainer_data_weight_binding.py
```
