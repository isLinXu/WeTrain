"""Native restore must reconstruct executable objects, not just load dictionaries."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import copy
import io

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import AdapterSpec
from wetrain.ops.adapters import LoRALinear
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
from wetrain.torch.torch_checkpoint import type_name


def make(*, seed=1, groups=False, scheduler=None, dtype=torch.float32, factories=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)).to(dtype=dtype)
    named = dict(model.named_parameters())
    parameters = ([{'params': [named['2.bias'], named['0.weight']], 'lr': 0.03},
                   {'params': [named['0.bias'], named['2.weight']], 'lr': 0.007, 'weight_decay': 0.02}]
                  if groups else model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=0.02, momentum=0.9)
    schedule = None
    if scheduler == 'step':
        schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    if scheduler == 'cosine':
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6, eta_min=0.001)
    x = torch.tensor([[1., 2.], [0., -1.]], dtype=dtype)
    y = torch.tensor([[0.5], [-0.5]], dtype=dtype)
    return TorchRuntimeAdapter(TorchComponents(
        model=model, optimizer=optimizer, dataloader=DataLoader(
            TensorDataset(x, y), batch_size=2, generator=torch.Generator().manual_seed(0)),
        loss_fn=nn.MSELoss(), scheduler=schedule, checkpoint_factories=factories,
    ))


def decode(data):
    return torch.load(io.BytesIO(data), weights_only=True)


def encode(payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("difficulty_scale", -0.25, "set_data_curriculum must be non-negative"),
        ("difficulty_scale", True, "set_data_curriculum must be a finite numeric scalar"),
        ("hard_sample_weight", -0.25, "set_hard_sample_weight must be non-negative"),
        ("hard_sample_weight", True, "set_hard_sample_weight must be a finite numeric scalar"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_negative_data_controls_in_checkpoint_fail_before_live_state_changes(field, value, error, legacy):
    source = make(seed=11)
    payload = decode(source.save_weights_bytes())
    payload[field] = value
    if legacy:
        payload.pop("native_contract")
    target = make(seed=17)
    before_model = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    before_optimizer = copy.deepcopy(target.components.optimizer.state_dict())

    with pytest.raises(ValueError, match=error):
        target.load_weights_bytes(encode(payload), allow_legacy=legacy)

    for name, tensor in before_model.items():
        torch.testing.assert_close(target.components.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert_tree(target.components.optimizer.state_dict(), before_optimizer)
    assert target._difficulty_scale == 1.0
    assert target._hard_sample_weight == 1.0


@pytest.mark.parametrize(
    "checkpoint_field,legacy",
    [("scheduler_state", False), ("scheduler_state", True), ("scheduler_init", False)],
)
def test_negative_scheduler_gamma_in_checkpoint_fails_before_live_state_changes(checkpoint_field, legacy):
    source = make(seed=13, scheduler="step")
    payload = decode(source.save_weights_bytes())
    if checkpoint_field == "scheduler_state":
        payload["scheduler"]["gamma"] = -0.25
    else:
        payload["native_contract"]["scheduler_init"]["gamma"] = -0.25
    if legacy:
        payload.pop("native_contract")
    target = make(seed=19, scheduler="step")
    before_model = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    before_optimizer = copy.deepcopy(target.components.optimizer.state_dict())

    with pytest.raises(ValueError, match="adjust_scheduler_gamma must be non-negative"):
        target.load_weights_bytes(encode(payload), allow_legacy=legacy)

    for name, tensor in before_model.items():
        torch.testing.assert_close(target.components.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert_tree(target.components.optimizer.state_dict(), before_optimizer)
    assert target.components.scheduler.gamma == pytest.approx(0.8)




def assert_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_tree(a, b)
    else:
        assert actual == expected


def assert_next_native_step(source, restored):
    x, y = next(iter(source.components.dataloader))
    source.components.optimizer.zero_grad(set_to_none=True)
    loss = source.components.loss_fn(source.components.model(x), y)
    loss.backward()
    source.components.optimizer.step()
    if source.components.scheduler is not None:
        source.components.scheduler.step()
    result = restored.step(None)
    assert result['metrics']['loss'] == pytest.approx(float(loss.detach()), rel=1.e-6)
    assert_tree(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())
    if source.components.scheduler is not None:
        assert_tree(restored.components.scheduler.state_dict(), source.components.scheduler.state_dict())


@pytest.mark.parametrize('target', ['sgd', 'adam', 'adamw'])
@pytest.mark.parametrize('schedule', [None, 'step', 'cosine'])
def test_optimizer_switch_restores_native_class_state_scheduler_and_next_steps(target, schedule):
    source = make(scheduler=schedule)
    source.switch_optimizer(target, learning_rate=0.01)
    source.step(None)
    source.step(None)
    restored = make(seed=55, scheduler='cosine' if schedule is None else None)
    restored.load_weights_bytes(source.save_weights_bytes())
    assert type(restored.components.optimizer) is type(source.components.optimizer)
    assert type(restored.components.scheduler) is type(source.components.scheduler)
    assert restored._optimizer_class is type(source.components.optimizer)
    for _ in range(3):
        assert_next_native_step(source, restored)


@pytest.mark.parametrize('mutation', ['freeze', 'lora', 'both'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_structural_mutations_restore_from_original_architecture(mutation, dtype):
    source = make(dtype=dtype, scheduler='step')
    source.switch_optimizer('adamw', learning_rate=0.01)
    if mutation in ('lora', 'both'):
        source.inject_lora(AdapterSpec(['0'], rank=2, alpha=3.))
    if mutation in ('freeze', 'both'):
        source.freeze_modules(['2' if mutation == 'both' else '0'])
    source.step(None)
    data = source.save_weights_bytes()
    restored = make(seed=5, dtype=dtype)
    model_identity = restored.components.model
    rng = torch.get_rng_state().clone()
    restored.load_weights_bytes(data)
    assert restored.components.model is model_identity
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert restored.frozen_parameter_names() == source.frozen_parameter_names()
    assert restored.active_adapters() == source.active_adapters()
    assert_tree(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_next_native_step(source, restored)
    # Mutation caches must describe the restored type as well.
    restored.rebuild_optimizer()
    assert isinstance(restored.components.optimizer, torch.optim.AdamW)
    assert restored.components.scheduler.optimizer is restored.components.optimizer


def test_named_parameter_groups_preserve_order_differential_lrs_and_momentum():
    source = make(groups=True, scheduler='step')
    source.step(None)
    source.step(None)
    restored = make(seed=4)
    restored.load_weights_bytes(source.save_weights_bytes())
    assert [g['lr'] for g in restored.components.optimizer.param_groups] == pytest.approx([0.0192, 0.00448])
    assert decode(restored.save_weights_bytes())['native_contract']['parameter_groups'] == [
        ['2.bias', '0.weight'], ['0.bias', '2.weight']]
    assert_next_native_step(source, restored)


@pytest.mark.parametrize('saved_lora', [False, True])
def test_restore_can_remove_or_replace_existing_lora(saved_lora):
    source = make()
    if saved_lora:
        source.inject_lora(AdapterSpec(['0'], rank=1, alpha=2.))
    source.step(None)
    restored = make(seed=5)
    restored.inject_lora(AdapterSpec(['0'], rank=3, alpha=4.))
    restored.freeze_modules(['2'])
    restored.load_weights_bytes(source.save_weights_bytes())
    assert isinstance(restored.components.model[0], LoRALinear) == saved_lora
    assert_next_native_step(source, restored)


def test_legacy_requires_explicit_migration():
    source = make()
    source.step(None)
    payload = decode(source.save_weights_bytes())
    del payload['native_contract']
    restored = make(seed=8)
    with pytest.raises(ValueError, match='Legacy checkpoint'):
        restored.load_weights_bytes(encode(payload))
    restored.load_weights_bytes(encode(payload), allow_legacy=True)
    assert_next_native_step(source, restored)
    assert decode(restored.save_weights_bytes())['native_contract']['schema_version'] == 1


def corrupt(payload, kind):
    contract = payload['native_contract']
    if kind == 'version':
        contract['schema_version'] = 999
    elif kind == 'optimizer_type':
        contract['optimizer_type'] = 'untrusted.module.ArbitraryClass'
    elif kind == 'shape':
        payload['model']['0.weight'] = torch.ones(1)
    elif kind == 'dtype':
        payload['model']['0.weight'] = payload['model']['0.weight'].double()
    elif kind == 'flags':
        contract['requires_grad']['missing'] = True
    elif kind == 'groups':
        payload['optimizer']['param_groups'] = []
    elif kind == 'names':
        contract['parameter_groups'][0][0] = 'does.not.exist'
    elif kind == 'duplicate':
        contract['parameter_groups'][0][1] = contract['parameter_groups'][0][0]
    elif kind == 'buffer':
        next(iter(payload['optimizer']['state'].values()))['exp_avg'] = torch.ones(1)
    elif kind == 'step':
        next(iter(payload['optimizer']['state'].values()))['step'] = torch.ones(2)
    elif kind == 'group_options':
        del payload['optimizer']['param_groups'][0]['betas']
    elif kind == 'missing_optimizer':
        payload['optimizer'] = None
    elif kind == 'scheduler':
        contract['scheduler_type'] = 'untrusted.Scheduler'
    elif kind == 'aliases':
        contract['parameter_aliases']['0.weight'] = '2.weight'


@pytest.mark.parametrize('kind', ['version', 'optimizer_type', 'shape', 'dtype', 'flags', 'groups',
                                  'names', 'duplicate', 'buffer', 'step', 'group_options',
                                  'missing_optimizer', 'scheduler', 'aliases'])
def test_incompatible_payloads_are_rejected_before_native_changes(kind):
    source = make(scheduler='step')
    source.switch_optimizer('adam')
    source.step(None)
    payload = decode(source.save_weights_bytes())
    corrupt(payload, kind)
    restored = make(seed=7)
    model_state = copy.deepcopy(restored.components.model.state_dict())
    optimizer = restored.components.optimizer
    flags = restored.frozen_parameter_names()
    with pytest.raises((ValueError, TypeError)):
        restored.load_weights_bytes(encode(payload))
    assert_tree(restored.components.model.state_dict(), model_state)
    assert restored.components.optimizer is optimizer
    assert restored.frozen_parameter_names() == flags


def test_bad_optimizer_after_lora_plan_does_not_freeze_or_replace_live_base():
    source = make()
    source.inject_lora(AdapterSpec(['0'], rank=1))
    payload = decode(source.save_weights_bytes())
    payload['optimizer']['param_groups'] = []
    restored = make(seed=7)
    base = restored.components.model[0]
    with pytest.raises(ValueError, match='parameter groups'):
        restored.load_weights_bytes(encode(payload))
    assert restored.components.model[0] is base
    assert base.weight.requires_grad


def test_unknown_scheduler_uses_explicit_caller_factory():
    source = make()
    source.components.scheduler = torch.optim.lr_scheduler.ExponentialLR(source.components.optimizer, gamma=0.7)
    source.step(None)
    data = source.save_weights_bytes()
    restored = make(seed=8)
    with pytest.raises(ValueError, match='scheduler type'):
        restored.load_weights_bytes(data)
    restored.components.checkpoint_factories = {
        type_name(source.components.scheduler): lambda optimizer, config, state: torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=state['gamma']),
    }
    restored.load_weights_bytes(data)
    assert_next_native_step(source, restored)


def test_unknown_optimizer_uses_explicit_caller_factory():
    source = make()
    source.components.optimizer = torch.optim.Adagrad(source.components.model.parameters(), lr=0.01)
    source.step(None)
    restored = make(seed=8, factories={
        type_name(source.components.optimizer): lambda groups, defaults: torch.optim.Adagrad(groups, **defaults),
    })
    restored.load_weights_bytes(source.save_weights_bytes())
    assert_next_native_step(source, restored)


def test_optimizer_factory_must_bind_checkpoint_parameters():
    source = make()
    unrelated = make(seed=3)
    restored = make(seed=8, factories={
        type_name(source.components.optimizer): lambda groups, defaults: unrelated.components.optimizer,
    })
    original = restored.components.optimizer
    with pytest.raises(ValueError, match='parameter bindings'):
        restored.load_weights_bytes(source.save_weights_bytes())
    assert restored.components.optimizer is original


def test_scheduler_factory_must_bind_restored_optimizer():
    source = make(scheduler='step')
    unrelated = make(seed=3, scheduler='step')
    restored = make(seed=8, factories={
        type_name(source.components.scheduler): lambda optimizer, config, state: unrelated.components.scheduler,
    })
    with pytest.raises(ValueError, match='incompatible binding'):
        restored.load_weights_bytes(source.save_weights_bytes())


def test_optimizer_export_error_is_not_converted_to_missing_state(monkeypatch):
    source = make()
    def fail():
        raise RuntimeError('optimizer export failed')
    monkeypatch.setattr(source.components.optimizer, 'state_dict', fail)
    with pytest.raises(RuntimeError, match='optimizer export failed'):
        source.save_weights_bytes()


def test_invalid_optimizer_export_is_rejected(monkeypatch):
    source = make()
    monkeypatch.setattr(source.components.optimizer, 'state_dict', lambda: None)
    with pytest.raises(ValueError, match='state dictionary'):
        source.save_weights_bytes()


@pytest.mark.parametrize('mutation', ['switch', 'freeze', 'lora', 'both'])
def test_experiment_resume_matches_uninterrupted_training(tmp_path, mutation):
    from wetrain.core.state import TrainingState
    from wetrain.governance.mutation_handler import MutationHandler
    from wetrain.torch.torch_backend import TorchExperiment

    def experiment(root, steps, seed):
        adapter = make(seed=seed, scheduler='step')
        c = adapter.components
        return (TorchExperiment('native-resume').artifacts(root)
                .torch(model=c.model, optimizer=c.optimizer, dataloader=c.dataloader,
                       loss_fn=c.loss_fn, scheduler=c.scheduler)
                .goal(primary_metric='loss', direction='min', target=0., max_steps=steps))

    def mutate(exp):
        provider = MutationHandler(exp.graph, TrainingState(), backend=exp.torch_adapter)
        provider.switch_optimizer('adamw', learning_rate=0.01)
        if mutation in ('lora', 'both'):
            provider.inject_adapters(['0'], rank=2, alpha=3.)
        if mutation in ('freeze', 'both'):
            provider.freeze_modules(['2'])

    uninterrupted = experiment(tmp_path / 'reference', 5, 1)
    mutate(uninterrupted)
    uninterrupted.run()
    first = experiment(tmp_path / 'resumed', 2, 1)
    mutate(first)
    first.run()
    restored = experiment(tmp_path / 'resumed', 5, 99)
    result = restored.resume(enabled=True).run()
    assert result.state.step == 5
    assert result.graph.get('optimizer').config['name'] == 'adamw'
    assert isinstance(restored.torch_adapter.components.optimizer, torch.optim.AdamW)
    for field in ('model', 'optimizer', 'scheduler'):
        assert_tree(getattr(restored.torch_adapter.components, field).state_dict(),
                    getattr(uninterrupted.torch_adapter.components, field).state_dict())
    assert restored.torch_adapter.frozen_parameter_names() == uninterrupted.torch_adapter.frozen_parameter_names()


def test_export_failure_preserves_published_generation(tmp_path, monkeypatch):
    from wetrain.core.runtime import Runtime
    from wetrain.memory.checkpoint import CheckpointManager
    from wetrain.torch.torch_backend import TorchExperiment

    adapter = make()
    c = adapter.components
    exp = (TorchExperiment('publication').torch(
        model=c.model, optimizer=c.optimizer, dataloader=c.dataloader, loss_fn=c.loss_fn)
        .goal(primary_metric='loss', direction='min', max_steps=3))
    manager = CheckpointManager(tmp_path)
    runtime = Runtime(step_fn=adapter.step, graph=exp.graph, goal=exp.goal_config,
                      backend=adapter, checkpoint_manager=manager)
    runtime.save_checkpoint()
    old_manifest = manager.load_latest()
    old_bytes = manager.load_weights_bytes(0)
    old_files = set(tmp_path.iterdir())

    def fail():
        raise RuntimeError('optimizer export failed')
    monkeypatch.setattr(c.optimizer, 'state_dict', fail)
    for step in (0, 1):
        runtime.state.step = step
        with pytest.raises(RuntimeError, match='optimizer export failed'):
            runtime.save_checkpoint()
        assert manager.load_latest() == old_manifest
        assert manager.load_weights_bytes(0) == old_bytes
        assert set(tmp_path.iterdir()) == old_files


def test_shared_parameters_preserve_aliases_and_next_step():
    def tied(seed):
        result = make(seed=seed)
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 1))
        model[1].weight = model[0].weight
        result.components.model = model
        result.components.optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        return result
    source, restored = tied(1), tied(9)
    source.step(None)
    restored.load_weights_bytes(source.save_weights_bytes())
    assert restored.components.model[0].weight is restored.components.model[1].weight
    assert_next_native_step(source, restored)


def test_compiled_model_rejects_structural_restore_before_changes():
    source = make()
    source.inject_lora(AdapterSpec(['0'], rank=1))
    restored = make(seed=4)
    restored._compile_enabled = True  # Guard injection; no claim of compiler execution.
    original = restored.components.model[0]
    with pytest.raises(ValueError, match='unwrapped, uncompiled'):
        restored.load_weights_bytes(source.save_weights_bytes())
    assert restored.components.model[0] is original
    assert original.weight.requires_grad
