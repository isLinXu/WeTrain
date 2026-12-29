"""Workload soak must preserve goal semantics and require valid success evidence."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from wetrain import Experiment, MemoryAgent, ReportAgent, SoakTestConfig
from wetrain.cli import main
from wetrain.stability import run_synthetic_bridge_soak, run_workload_bridge_soak
from wetrain.stability.helpers import metric_improvement, safe_float


def experiment(metric='accuracy', direction='max', target=None, steps=4):
    return (Experiment('goal-contract').optimizer('sgd', learning_rate=1.)
            .goal(primary_metric=metric, direction=direction, target=target, max_steps=steps)
            .agent(MemoryAgent()).agent(ReportAgent()))


def checks(report):
    return {check.code: check.passed for check in report.checks}


@pytest.mark.parametrize(('metric', 'direction', 'values'), [
    ('accuracy', 'max', [.1, .2, .3, .4]),
    ('loss', 'min', [1., 0., -1., -2.]),
    ('reward', 'max', [-4., -3., -2., -1.]),
    ('perplexity', 'min', [4., 3., 2., 1.]),
])
@pytest.mark.parametrize('explicit_config', [False, True])
@pytest.mark.parametrize('layered', [False, True])
def test_target_none_keeps_full_budget_and_declared_metric(tmp_path, monkeypatch, metric, direction, values,
                                                         explicit_config, layered):
    monkeypatch.chdir(tmp_path)
    exp = experiment(metric, direction)
    original = asdict(exp.goal_config)
    calls = []

    def step(ctx):
        calls.append(ctx.step)
        metrics = {metric: values[ctx.step - 1]}
        return {'metrics': metrics} if layered else metrics

    config = (SoakTestConfig(name=exp.name, steps=4, artifact_dir=tmp_path,
                            target_loss=-1000. if direction == 'max' else 1000.)
              if explicit_config else None)
    report = run_workload_bridge_soak(exp, step, config)
    assert calls == [1, 2, 3, 4]
    assert asdict(exp.goal_config) == original
    assert report.to_dict()['goal'] == original
    assert report.passed
    assert report.status == 'max_steps_reached'
    assert report.first_metric == values[0]
    assert report.final_metric == values[-1]
    assert report.metric_improvement == pytest.approx(3. if metric != 'accuracy' else .3)


@pytest.mark.parametrize(('metric', 'direction', 'value'), [('accuracy', 'max', .1), ('loss', 'min', -.1)])
def test_constant_objective_without_target_does_not_claim_effectiveness(tmp_path, metric, direction, value):
    report = run_workload_bridge_soak(experiment(metric, direction), lambda ctx: {metric: value},
                                     SoakTestConfig(steps=4, artifact_dir=tmp_path))
    assert report.steps_completed == 4
    assert report.status == 'max_steps_reached'
    assert report.goal['target'] is None
    assert not report.passed
    assert checks(report)['completed_requested_steps']
    assert not checks(report)['primary_metric_improved']


@pytest.mark.parametrize(('direction', 'target', 'values', 'count'), [
    ('min', .4, [.8, .3, .2, .1], 2), ('max', .8, [.3, .8, .9, 1.], 2),
    ('min', 0., [0., -1., -2., -3.], 1), ('max', 0., [-1., 0., 1., 2.], 2),
])
def test_explicit_target_including_zero_controls_early_stop(tmp_path, direction, target, values, count):
    exp = experiment('objective', direction, target)
    calls = []

    def step(ctx):
        calls.append(ctx.step)
        return {'objective': values[ctx.step - 1]}

    report = run_workload_bridge_soak(exp, step, SoakTestConfig(steps=4, artifact_dir=tmp_path, target_loss=999.))
    assert exp.goal_config.target == target
    assert report.passed and report.status == 'goal_reached'
    assert report.steps_completed == len(calls) == count
    assert report.goal['target'] == target
    assert checks(report)['completed_requested_steps']


@pytest.mark.parametrize(('direction', 'value'), [('max', float('inf')), ('min', -float('inf')),
                                                 ('max', float('nan')), ('max', True), ('max', '1.0')])
def test_nonfinite_or_nonnumeric_final_metric_cannot_pass_soak(tmp_path, direction, value):
    report = run_workload_bridge_soak(experiment('objective', direction, 0.), lambda ctx: {'objective': value},
                                     SoakTestConfig(steps=4, artifact_dir=tmp_path))
    assert not report.passed
    assert report.final_metric is None
    assert not checks(report)['primary_metric_present']
    assert not checks(report)['primary_metric_improved']
    if report.status == 'goal_reached':
        assert not checks(report)['completed_requested_steps']
        assert not checks(report)['terminal_status']


@pytest.mark.parametrize('target', [None, .9, 1.0])
def test_goal_status_alone_does_not_prove_target_success(tmp_path, target):
    exp = experiment(target=target)

    def step(ctx):
        ctx.bridge.state.status = 'goal_reached'
        return {'accuracy': .2}

    report = run_workload_bridge_soak(exp, step, SoakTestConfig(steps=4, artifact_dir=tmp_path))
    assert report.status == 'goal_reached'
    assert not report.passed
    assert not checks(report)['terminal_status']
    assert not checks(report)['completed_requested_steps']
    assert not checks(report)['primary_metric_improved']


def test_soak_budget_override_keeps_other_goal_fields(tmp_path):
    exp = experiment(steps=10)
    exp.goal_config.steps_per_epoch = 2
    report = run_workload_bridge_soak(exp, lambda ctx: {'accuracy': ctx.step / 10.},
                                     SoakTestConfig(steps=3, artifact_dir=tmp_path))
    assert report.passed and report.steps_completed == 3
    assert report.goal == {'primary_metric': 'accuracy', 'direction': 'max', 'target': None,
                           'max_steps': 3, 'steps_per_epoch': 2}


def test_synthetic_soak_still_uses_its_configured_loss_target(tmp_path):
    report = run_synthetic_bridge_soak(SoakTestConfig(steps=10, artifact_dir=tmp_path, target_loss=.9))
    assert report.passed and report.steps_completed == 1
    assert report.status == 'goal_reached'
    assert report.goal['primary_metric'] == 'loss'
    assert report.goal['target'] == .9


@pytest.mark.parametrize('value', [True, '1', float('nan'), float('inf'), -float('inf'), 10 ** 400])
def test_stability_numeric_helpers_reject_invalid_evidence(value):
    assert safe_float(value) is None


def test_metric_difference_overflow_is_not_reported_as_infinite_improvement():
    assert metric_improvement(-1e308, 1e308, 'max') is None
    assert metric_improvement(1e308, -1e308, 'min') is None


def test_numpy_float64_target_produces_json_serializable_checks(tmp_path):
    numpy = pytest.importorskip('numpy')
    report = run_workload_bridge_soak(experiment(target=numpy.float64(.2)), lambda ctx: {'accuracy': .3},
                                     SoakTestConfig(steps=4, artifact_dir=tmp_path))
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload['passed'] is True
    assert payload['steps_completed'] == 1
    assert payload['goal']['target'] == .2


@pytest.mark.parametrize('target', [None, 1.])
def test_real_torch_classification_matches_native_budget_and_target_stop(tmp_path, target):
    torch = pytest.importorskip('torch')
    samples, labels = torch.tensor([[1.], [-1.]]), torch.tensor([0, 1])

    def model_and_optimizer():
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-5.], [5.]]))
        return model, torch.optim.SGD(model.parameters(), lr=1.)

    def train(model, optimizer):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(samples), labels)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            accuracy = (model(samples).argmax(dim=1) == labels).float().mean().item()
        return {'accuracy': accuracy, 'loss': loss.item()}

    native, native_optimizer = model_and_optimizer()
    expected = []
    for _ in range(8):
        metrics = train(native, native_optimizer)
        expected.append(metrics)
        if target is not None and metrics['accuracy'] >= target:
            break
    model, optimizer = model_and_optimizer()
    observed = []

    def step(ctx):
        result = train(model, optimizer)
        observed.append(result)
        return {'metrics': result}

    report = run_workload_bridge_soak(experiment(target=target, steps=8), step,
                                     SoakTestConfig(steps=8, artifact_dir=tmp_path))
    assert report.passed
    assert observed == expected
    assert report.steps_completed == len(expected)
    assert report.status == ('max_steps_reached' if target is None else 'goal_reached')
    torch.testing.assert_close(model.weight, native.weight, rtol=0, atol=0)
    assert report.first_metric == 0. and report.final_metric == 1.


def test_cli_workload_without_target_reports_full_run_and_failed_effectiveness(tmp_path, capsys):
    factory = tmp_path / 'workload.py'
    factory.write_text('''
from wetrain import Experiment, MemoryAgent, ReportAgent

def build():
    experiment = (Experiment('accuracy-cli').optimizer('sgd', learning_rate=.1)
                  .goal(primary_metric='accuracy', direction='max', target=None, max_steps=4)
                  .agent(MemoryAgent()).agent(ReportAgent()))
    return experiment, lambda context: {'accuracy': .1}
''')
    exit_code = main(['readiness', 'workload', '--factory', f'{factory}:build', '--root', str(tmp_path),
                      '--steps', '4', '--json'])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert payload['goal']['target'] is None
    assert payload['steps_completed'] == 4 and payload['status'] == 'max_steps_reached'
    assert not payload['passed']
