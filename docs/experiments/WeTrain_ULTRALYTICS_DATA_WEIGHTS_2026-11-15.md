# Ultralytics YOLO data-weight control evidence (2026-11-15)

This record verifies that a governed WeTrain `DataWeightsBinding` changes data
actually consumed by a real Ultralytics training update, and that the Agent
path matches a manual native control.

## Environment and scope

- Python 3.12.3, PyTorch 2.5.1+cu124, CPU execution
- Ultralytics 8.4.101 from the local YOLO-Master checkout
- Randomly initialized `yolo26n.yaml`; two synthetic classes/sources named
  `easy` and `hard`
- A custom `DetectionTrainer.get_dataloader` uses Ultralytics'
  `build_dataloader(..., batch_sampler=...)` with zero workers. The sampler
  reads the live source-weight mapping each epoch.
- Two training epochs, one native optimizer update per epoch

This is a real Ultralytics loop with a caller-supplied sampler. It does not
claim that stock YOLO assigns semantic weights to named data sources.

## Comparison

`tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_consumes_governed_source_weights`
uses the shared `assert_backend_update_contract` across four runs:

| Run | Source batches consumed | Result |
| --- | --- | --- |
| Native baseline | `easy, easy` | Reference |
| WeTrain observe-only | `easy, easy` | Model, optimizer, losses and controls match baseline |
| Manual native change after epoch 1 | `easy, hard` | Controlled reference |
| WeTrain Agent change after epoch 1 | `easy, hard` | Model, optimizer, losses and controls match manual reference |

The test records both sampler weight snapshots and `trainer.batch["im_file"]`
at the native batch boundary, so readback alone is not treated as proof of
consumption. The epoch-end callback writes the new mapping after epoch 1, and
the next batch-sampler iteration consumes it during epoch 2.

The real YOLO data-weight test passed in 23.63 seconds. The existing real YOLO
CPU learning-rate/stop comparison also passed in the same environment (28.01
seconds).

## Multi-worker prefetch boundary

`test_real_ultralytics_yolo_prefetch_resets_after_governed_source_weight_write`
uses Ultralytics' actual `InfiniteDataLoader` with two workers and a two-batch
epoch. The test confirms that the loader has already requested more than one
epoch of batch indices, then applies a governed Agent update at
`on_fit_epoch_end`. Its caller-owned `DataWeightsBinding.write` callback updates
the live mapping and calls `train_loader.reset()` at that safe boundary. The
test confirms the sampler has requested batches beyond the first epoch before
the Agent update. The following epoch's actual batches are both from `hard`; the
test also checks the sampler's weight snapshots and the adapter's intervention
count. It passed in 5.21 seconds in the environment above.

This worker test exercises the real Ultralytics loader, worker prefetch,
DataWeightsBinding and YOLO callback adapter with a small `TensorDataset`; it is
not a full DetectionTrainer/model-update run. The full model-update comparison
above remains the zero-worker test. Loader reset behavior is version-specific,
so integrations should verify it against the Ultralytics release they use.

Run the data-weight check in an environment with the tested Ultralytics and
PyTorch dependencies:

```bash
PYTHONPATH=src pytest -q tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_consumes_governed_source_weights
PYTHONPATH=src pytest -q tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_prefetch_resets_after_governed_source_weight_write
```

## Limits

The model-update result covers this local Ultralytics 8.4.101 checkout, a
custom trainer sampler, CPU, one process, zero workers, synthetic images and
two updates. The separate worker test covers `InfiniteDataLoader` prefetch with
two workers and an epoch-boundary reset, but does not run a YOLO model update.
Neither test establishes behavior for other Ultralytics releases, default
samplers, distributed training, real dataset quality, or model-quality
improvement.
