"""Actual worker-prefetched samples must match the native sampler epoch.

DistributedSampler ranks are exercised without a DDP process group. Worker
processes use spawn; persistent and non-persistent prefetch paths are real.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import copy
import io
import random

import pytest
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, IterableDataset, Sampler, TensorDataset

from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter

pytestmark = pytest.mark.torch


def loader_for(*, workers=0, persistent=False, prefetch=2, rank=0, start=0, batch_size=3, explicit=False):
    values = torch.arange(17.).reshape(-1, 1)
    dataset = TensorDataset(values, values / 17.)
    sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=41, shuffle=True)
    sampler.set_epoch(start)
    kwargs = dict(num_workers=workers, generator=torch.Generator().manual_seed(100))
    if workers:
        kwargs.update(multiprocessing_context='spawn', persistent_workers=persistent, prefetch_factor=prefetch)
    if explicit:
        loader = DataLoader(dataset, batch_sampler=BatchSampler(sampler, batch_size, drop_last=True), **kwargs)
    else:
        loader = DataLoader(dataset, sampler=sampler, batch_size=batch_size, **kwargs)
    return loader, sampler


def adapter_for(loader):
    model = nn.Linear(1, 1)
    return TorchRuntimeAdapter(TorchComponents(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.001),
        dataloader=loader, loss_fn=nn.MSELoss(),
    ))


def shutdown(adapter):
    iterator = adapter._iterator
    if hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()


def expected_indices(sampler, epoch, *, batch_size=3, drop_last=False):
    oracle = DistributedSampler(sampler.dataset, num_replicas=sampler.num_replicas,
                                rank=sampler.rank, seed=sampler.seed, shuffle=sampler.shuffle)
    oracle.set_epoch(epoch)
    if batch_size is None:
        return list(oracle)
    return [index for batch in BatchSampler(oracle, batch_size, drop_last) for index in batch]


def consume_epoch(adapter):
    return [int(value) for _ in range(len(adapter.components.dataloader))
            for value in adapter._next_batch()[0].flatten()]


@pytest.mark.parametrize('workers,persistent,prefetch', [(0, False, 2), (1, False, 2), (1, True, 2), (2, True, 3)])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('start', [0, 5])
def test_prefetched_samples_match_native_epochs(workers, persistent, prefetch, rank, start):
    loader, sampler = loader_for(workers=workers, persistent=persistent, prefetch=prefetch, rank=rank, start=start)
    adapter = adapter_for(loader)
    try:
        actual = [consume_epoch(adapter) for _ in range(3)]
        expected = [expected_indices(sampler, epoch) for epoch in range(start, start + 3)]
        assert actual == expected
        assert actual[0] != actual[1]
        assert sampler.epoch == start + 2
    finally:
        shutdown(adapter)


@pytest.mark.parametrize('explicit,batch_size', [(True, 4), (False, None)])
def test_effective_sampler_with_custom_batching_or_unbatched_data(explicit, batch_size):
    loader, sampler = loader_for(workers=1, persistent=True, start=3, rank=1,
                                 explicit=explicit, batch_size=batch_size)
    adapter = adapter_for(loader)
    try:
        for epoch in range(3, 6):
            assert consume_epoch(adapter) == expected_indices(
                sampler, epoch, batch_size=batch_size, drop_last=explicit)
    finally:
        shutdown(adapter)


@pytest.mark.parametrize('workers,persistent', [(0, False), (1, False), (1, True)])
@pytest.mark.parametrize('legacy', [False, True])
def test_weight_restore_restarts_configured_epoch_and_resets_advance_counter(workers, persistent, legacy):
    loader, sampler = loader_for(workers=workers, persistent=persistent, start=4)
    adapter = adapter_for(loader)
    try:
        consume_epoch(adapter)
        adapter._next_batch()  # Some batches of epoch 5 are already prefetched.
        data = adapter.save_weights_bytes()
        if legacy:
            payload = torch.load(io.BytesIO(data), weights_only=True)
            del payload['native_contract']
            output = io.BytesIO()
            torch.save(payload, output)
            data = output.getvalue()
        sampler.set_epoch(11)  # Explicit caller choice; not a saved data cursor.
        adapter.load_weights_bytes(data, allow_legacy=legacy)
        assert consume_epoch(adapter) == expected_indices(sampler, 11)
        assert consume_epoch(adapter) == expected_indices(sampler, 12)
    finally:
        shutdown(adapter)


class CountingLoader(DataLoader):
    iterations = 0

    def __iter__(self):
        self.iterations += 1
        return super().__iter__()


class StochasticWorkerDataset(torch.utils.data.Dataset):
    """Exercise Python, NumPy and Torch worker-local randomness."""

    def __len__(self):
        return 12

    def __getitem__(self, index):
        import numpy as np

        inputs = torch.tensor(
            [float(index), random.random(), float(np.random.random()), float(torch.rand(()))],
            dtype=torch.float32,
        )
        return inputs, inputs.sum().reshape(1)


class StochasticDatasetIdentityProvider:
    def state_dict(self):
        return {"dataset": "stochastic-worker-v1", "length": 12}

    def validate_state_dict(self, state):
        if state != {"dataset": "stochastic-worker-v1", "length": 12}:
            raise ValueError("stochastic dataset identity does not match")

    def load_state_dict(self, state):
        self.validate_state_dict(state)


def worker_replay_adapter(seed, *, num_workers=1):
    torch.manual_seed(seed)
    loader = DataLoader(
        StochasticWorkerDataset(),
        batch_size=3,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=False,
        prefetch_factor=2,
        multiprocessing_context='spawn',
        generator=torch.Generator().manual_seed(seed + 1000),
    )
    model = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.9)
    adapter = TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=loader,
            loss_fn=nn.MSELoss(),
            data_state_provider=StochasticDatasetIdentityProvider(),
            capture_rng_state=True,
            replay_worker_rng_state=True,
        )
    )
    return adapter, loader


def test_initial_iterator_created_only_after_final_loader_selection(monkeypatch):
    original, _ = loader_for()
    wrapped, sampler = loader_for(start=7)
    original = CountingLoader(original.dataset, batch_size=3)
    wrapped = CountingLoader(wrapped.dataset, sampler=sampler, batch_size=3)
    # Selection injection only; this does not claim a real process-group wrap.
    monkeypatch.setattr('wetrain.torch.torch_utils.maybe_wrap_distributed_dataloader', lambda *a, **kw: wrapped)
    adapter = adapter_for(original)
    assert original.iterations == 0
    assert wrapped.iterations == 1
    assert consume_epoch(adapter) == expected_indices(sampler, 7)


def test_iterator_creation_failure_does_not_skip_an_epoch(monkeypatch):
    loader, sampler = loader_for()
    adapter = adapter_for(loader)
    consume_epoch(adapter)
    original = DataLoader.__iter__
    failed = False

    def fail_once(self):
        nonlocal failed
        if self is loader and not failed:
            failed = True
            raise RuntimeError('iterator construction failed')
        return original(self)

    monkeypatch.setattr(DataLoader, '__iter__', fail_once)
    with pytest.raises(RuntimeError, match='iterator construction failed'):
        adapter._next_batch()
    assert consume_epoch(adapter) == expected_indices(sampler, 1)


def test_custom_sampler_keeps_its_native_iteration_policy():
    class CustomSampler(Sampler):
        def __iter__(self):
            return iter([2, 0, 1])

        def __len__(self):
            return 3

        def set_epoch(self, epoch):
            raise AssertionError('No implicit epoch mutation for arbitrary custom samplers')

    values = torch.arange(3.).reshape(-1, 1)
    loader = DataLoader(TensorDataset(values, values), batch_size=1, sampler=CustomSampler())
    adapter = adapter_for(loader)
    assert consume_epoch(adapter) == [2, 0, 1]
    assert consume_epoch(adapter) == [2, 0, 1]


@pytest.mark.parametrize('optimizer_type', [torch.optim.SGD, torch.optim.AdamW])
def test_real_training_matches_native_worker_loop_across_epochs(optimizer_type):
    managed_loader, sampler = loader_for(workers=1, persistent=True, start=5)
    native_loader, native_sampler = loader_for(workers=1, persistent=True, start=5)
    torch.manual_seed(17)
    native_model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
    managed_model = copy.deepcopy(native_model)
    native_optimizer = optimizer_type(native_model.parameters(), lr=.001)
    managed_optimizer = optimizer_type(managed_model.parameters(), lr=.001)
    native_scheduler = torch.optim.lr_scheduler.StepLR(native_optimizer, step_size=2, gamma=.9)
    managed_scheduler = torch.optim.lr_scheduler.StepLR(managed_optimizer, step_size=2, gamma=.9)
    adapter = TorchRuntimeAdapter(TorchComponents(
        model=managed_model, optimizer=managed_optimizer, dataloader=managed_loader,
        loss_fn=nn.MSELoss(), scheduler=managed_scheduler,
    ))
    try:
        for epoch in range(5, 8):
            native_sampler.set_epoch(epoch)
            for inputs, targets in native_loader:
                native_optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(native_model(inputs), targets)
                loss.backward()
                native_optimizer.step()
                native_scheduler.step()
                result = adapter.step(None)
                assert result['metrics']['loss'] == float(loss.detach())
                for native, managed in zip(native_model.parameters(), managed_model.parameters(), strict=True):
                    torch.testing.assert_close(managed, native, rtol=0, atol=0)
                assert native_scheduler.state_dict() == managed_scheduler.state_dict()
        assert sampler.epoch == 7
    finally:
        shutdown(adapter)
        iterator = getattr(native_loader, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()


def test_stochastic_worker_training_matches_native_updates_across_epochs():
    pytest.importorskip('numpy')
    generator_seed = 713
    native_loader = DataLoader(
        StochasticWorkerDataset(), batch_size=3, shuffle=True, num_workers=1,
        persistent_workers=True, prefetch_factor=2,
        multiprocessing_context='spawn', generator=torch.Generator().manual_seed(generator_seed),
    )
    managed_loader = DataLoader(
        StochasticWorkerDataset(), batch_size=3, shuffle=True, num_workers=1,
        persistent_workers=True, prefetch_factor=2,
        multiprocessing_context='spawn', generator=torch.Generator().manual_seed(generator_seed),
    )
    torch.manual_seed(29)
    native_model = nn.Linear(4, 1)
    managed_model = copy.deepcopy(native_model)
    native_optimizer = torch.optim.SGD(native_model.parameters(), lr=0.002, momentum=0.9)
    managed_optimizer = torch.optim.SGD(managed_model.parameters(), lr=0.002, momentum=0.9)
    adapter = TorchRuntimeAdapter(
        TorchComponents(
            model=managed_model,
            optimizer=managed_optimizer,
            dataloader=managed_loader,
            loss_fn=nn.MSELoss(),
        )
    )
    try:
        for _ in range(3):
            batches = 0
            for inputs, targets in native_loader:
                native_optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(native_model(inputs), targets)
                loss.backward()
                native_optimizer.step()

                result = adapter.step(None)
                assert result['metrics']['loss'] == float(loss.detach())
                for native, managed in zip(native_model.parameters(), managed_model.parameters(), strict=True):
                    torch.testing.assert_close(managed, native, rtol=0, atol=0)
                batches += 1
            assert batches == len(native_loader)
        for native_parameter, managed_parameter in zip(
            native_model.parameters(), managed_model.parameters(), strict=True
        ):
            for key, native_value in native_optimizer.state[native_parameter].items():
                managed_value = managed_optimizer.state[managed_parameter][key]
                if isinstance(native_value, torch.Tensor):
                    torch.testing.assert_close(managed_value, native_value, rtol=0, atol=0)
                else:
                    assert managed_value == native_value
    finally:
        shutdown(adapter)
        iterator = getattr(native_loader, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()


@pytest.mark.parametrize('num_workers', [1, 2])
def test_worker_rng_replay_restores_the_next_epoch_exactly(num_workers):
    source, source_loader = worker_replay_adapter(seed=31, num_workers=num_workers)
    restored = None
    try:
        for _ in range(len(source_loader)):
            source.step(None)
        assert source.checkpoint_ready()
        checkpoint = source.save_weights_bytes()
        expected = source.step(None)

        restored, _ = worker_replay_adapter(seed=97, num_workers=num_workers)
        restored.load_weights_bytes(checkpoint)
        actual = restored.step(None)
        assert actual['metrics']['loss'] == pytest.approx(expected['metrics']['loss'], rel=0, abs=0)
        for source_parameter, restored_parameter in zip(
            source.components.model.parameters(), restored.components.model.parameters(), strict=True
        ):
            torch.testing.assert_close(restored_parameter, source_parameter, rtol=0, atol=0)
        for source_parameter, restored_parameter in zip(
            source.components.model.parameters(), restored.components.model.parameters(), strict=True
        ):
            for key, source_value in source.components.optimizer.state[source_parameter].items():
                restored_value = restored.components.optimizer.state[restored_parameter][key]
                if isinstance(source_value, torch.Tensor):
                    torch.testing.assert_close(restored_value, source_value, rtol=0, atol=0)
                else:
                    assert restored_value == source_value
    finally:
        shutdown(source)
        if restored is not None:
            shutdown(restored)


def test_worker_rng_replay_rejects_mid_epoch_checkpoint():
    adapter, _ = worker_replay_adapter(seed=31)
    try:
        adapter.step(None)
        assert not adapter.checkpoint_ready()
        with pytest.raises(ValueError, match='only valid after the final batch'):
            adapter.save_weights_bytes()
    finally:
        shutdown(adapter)


@pytest.mark.parametrize(
    "configuration, message",
    [
        ("rng_capture_disabled", "requires capture_rng_state=True"),
        ("missing_provider", "requires data_state_provider"),
        ("missing_generator", "requires an explicit DataLoader generator"),
        ("persistent_workers", "requires persistent_workers=False"),
        ("iterable_dataset", "requires a finite map-style Dataset"),
    ],
)
def test_worker_rng_replay_rejects_unsupported_configurations(configuration, message):
    dataset = StochasticWorkerDataset()
    if configuration == "iterable_dataset":
        class FiniteIterableDataset(IterableDataset):
            def __iter__(self):
                for _ in range(12):
                    yield torch.zeros(4), torch.zeros(1)

        dataset = FiniteIterableDataset()

    loader_kwargs = {
        "batch_size": 3,
        "num_workers": 1,
        "persistent_workers": configuration == "persistent_workers",
        "multiprocessing_context": "spawn",
    }
    if configuration != "missing_generator":
        loader_kwargs["generator"] = torch.Generator().manual_seed(9)
    loader = DataLoader(dataset, **loader_kwargs)
    model = nn.Linear(4, 1)
    provider = None if configuration == "missing_provider" else StochasticDatasetIdentityProvider()
    components = TorchComponents(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
        dataloader=loader,
        loss_fn=nn.MSELoss(),
        data_state_provider=provider,
        capture_rng_state=configuration != "rng_capture_disabled",
        replay_worker_rng_state=True,
    )

    with pytest.raises(ValueError, match=message):
        TorchRuntimeAdapter(components)
