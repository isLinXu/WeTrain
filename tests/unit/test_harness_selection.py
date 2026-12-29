"""Performance selection requires successful execution and measured timing evidence."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from wetrain.cli import main
from wetrain.cli.handlers import _extract_harness_records
from wetrain.core.callback import CallbackContext, ProfilingCallback
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph
from wetrain.core.state import TrainingState
from wetrain.harness import BottleneckAnalyzer, HarnessReporter, StepProfiler


def report(mean=10., count=2, status='completed', **extra):
    return {
        'status': status,
        'training_steps': extra.pop('training_steps', 10),
        'warmup_steps': extra.pop('warmup_steps', 0),
        'measurement_basis': extra.pop('measurement_basis', 'per_step_latency'),
        'summary': {'count': count, 'total_ms': {'mean': mean}},
        'records': [{'step': step} for step in range(1, count + 1)]
        if type(count) is int and count >= 0 else [],
        'recommendations': [str(mean)],
        **extra,
    }


@pytest.mark.parametrize('status', [None, 'failed', 'error', 'running', 'initialized', 'cancelled',
                                    'stopped_by_operator', 'timeout', 'unknown'])
def test_unsuccessful_or_unknown_runs_cannot_win_even_with_fast_samples(status):
    result = HarnessReporter.comparison_summary([report(.01, status=status), report(10.)])
    assert result['winner'] == result['summary']['worst_index'] == 1
    assert result['summary']['speedup_ratio'] == 1.
    assert not result['configs'][0]['eligible']
    assert result['configs'][0]['status'] == status
    assert result['recommendations'] == ['10.0']


@pytest.mark.parametrize('bad', [
    {'summary': {}}, {'summary': None}, {'summary': {'count': 1, 'total_ms': None}},
    report(count=0), report(count=True), report(count=-1), report(count=1.5), report(count='2'),
    report(None), report(0.), report(-1.), report(float('nan')), report(float('inf')),
    report(True), report('1'), report(10 ** 400), report(profiling_error='summary unavailable'),
])
def test_invalid_timing_evidence_is_excluded_without_fabricating_zero(bad):
    bad = {'status': 'completed', **bad}
    result = HarnessReporter.comparison_summary([bad, report(10.)])
    assert result['winner'] == 1
    assert result['configs'][0]['exclusion_reason']
    assert result['configs'][0]['p95_total_ms'] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('status', ['completed', 'goal_reached', 'max_steps_reached', 'stopped'])
def test_known_success_status_and_positive_timing_are_eligible(status):
    result = HarnessReporter.comparison_summary([report(status=status)])
    assert result['winner'] == 0
    assert result['configs'][0]['eligible']


def test_indices_ties_recommendations_and_ratio_use_only_eligible_candidates():
    reports = [report(.01, status='failed'), report(20.), report(5.), report(5.), report(1000., count=0)]
    result = HarnessReporter.comparison_summary(reports)
    assert result['winner'] == 2
    assert result['summary'] == {
        'best_index': 2,
        'worst_index': 1,
        'speedup_ratio': 4.,
        'measurement_basis': 'per_step_latency',
        'comparison_unit': 'step',
    }
    assert result['recommendations'] == ['5.0']
    assert len(result['configs']) == 5


@pytest.mark.parametrize(
    ('left', 'right', 'reason'),
    [
        (report(5., count=2), report(10., count=3), 'equal timing sample counts'),
        (
            report(5., training_steps=10),
            report(10., training_steps=12),
            'equal or known training-step budgets',
        ),
        (
            report(5., training_steps=None),
            report(10., training_steps=None),
            'equal or known training-step budgets',
        ),
        (
            report(5., warmup_steps=1),
            report(10., warmup_steps=2),
            'equal or known warmup-step counts',
        ),
        (
            report(5., measurement_basis='per_step_latency'),
            report(10., measurement_basis='per_token_latency'),
            'equal measurement bases',
        ),
        (
            report(5., records=[{'step': 1}, {'step': 2}]),
            report(10., records=[{'step': 2}, {'step': 3}]),
            'matching measured step IDs',
        ),
    ],
)
def test_workload_mismatches_cannot_produce_a_benchmark_winner(left, right, reason):
    result = HarnessReporter.comparison_summary([left, right])

    assert result['winner'] is None
    assert all(not config['eligible'] for config in result['configs'])
    assert all(reason in config['exclusion_reason'] for config in result['configs'])


def test_all_invalid_and_empty_inputs_have_no_winner_or_recommendations():
    for reports in ([], [report(0.), report(1., status='failed')]):
        result = HarnessReporter.comparison_summary(reports)
        assert result['winner'] is None
        assert result['summary'] == {}
        assert not result['recommendations']


def test_unrepresentable_speedup_is_unknown_instead_of_infinity():
    result = HarnessReporter.comparison_summary([report(5e-324), report(1e308)])
    assert result['winner'] == 0
    assert result['summary']['speedup_ratio'] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('diagnostics', [
    {}, {'latency_breakdown': {'forward_ms': 1.}}, {'latency_breakdown': None},
    {'step_latency_ms': True}, {'step_latency_ms': float('nan')}, {'step_latency_ms': float('inf')},
    {'step_latency_ms': -1.}, {'step_latency_ms': '1'}, {'step_latency_ms': 10 ** 400},
    {'latency_breakdown': {'total_ms': 2., 'forward_ms': float('nan')}},
])
def test_invalid_samples_are_reported_and_cannot_bias_a_valid_mean(diagnostics):
    profiler = StepProfiler()
    profiler.record(1, {'step_latency_ms': 10.})
    profiler.record(2, diagnostics)
    result = HarnessReporter(profiler, BottleneckAnalyzer(), run_status='completed').to_dict()
    assert result['summary']['count'] == 1
    assert result['summary']['total_ms']['mean'] == 10.
    assert result['rejected_samples'][0]['step'] == 2
    assert 'reason' in result['rejected_samples'][0]
    comparison = HarnessReporter.comparison_summary([result])
    assert comparison['winner'] is None
    assert comparison['configs'][0]['exclusion_reason'] == 'profile contains rejected timing samples'
    json.dumps(result, allow_nan=False)


def test_explicit_zero_sample_is_retained_but_all_zero_mean_is_not_rankable():
    profiler = StepProfiler()
    profiler.record(1, {'step_latency_ms': 0.})
    assert len(profiler.records) == 1 and not profiler.rejected_samples
    result = HarnessReporter(profiler, BottleneckAnalyzer(), run_status='completed').to_dict()
    assert HarnessReporter.comparison_summary([result])['winner'] is None
    profiler.record(2, {'step_latency_ms': 10.})
    result = HarnessReporter(profiler, BottleneckAnalyzer(), run_status='completed').to_dict()
    assert result['summary']['total_ms']['mean'] == 5.
    assert HarnessReporter.comparison_summary([result])['winner'] == 0


@pytest.mark.parametrize('value', [True, '1', None, float('nan')])
def test_history_extraction_does_not_coerce_invalid_totals_into_measurements(value):
    state = TrainingState(status='max_steps_reached')
    state.history = {'metrics.step_latency_ms': [(1, value), (2, 10.)]}
    profiler = _extract_harness_records(SimpleNamespace(state=state))
    assert len(profiler.records) == len(profiler.rejected_samples) == 1
    assert profiler.records[0].total_ms == 10.


def test_diagnostic_scalar_fallback_is_a_real_sample():
    state = TrainingState(step=1, diagnostics={'step_latency_ms': 3.})
    profiler = _extract_harness_records(SimpleNamespace(state=state))
    assert profiler.summary()['total_ms']['mean'] == 3.


def test_warmup_removes_valid_and_rejected_samples_from_the_same_native_steps():
    profiler = StepProfiler()
    profiler.record(1, {'step_latency_ms': 100.})
    profiler.record(2, {'step_latency_ms': float('nan')})
    profiler.record(3, {'step_latency_ms': 10.})

    profiler.discard_warmup(2)

    assert [record.step for record in profiler.records] == [3]
    assert profiler.rejected_samples == []
    assert profiler.summary()['count'] == 1


@pytest.mark.parametrize('warmup_steps', [-1, True, 1.5])
def test_warmup_rejects_invalid_step_counts(warmup_steps):
    with pytest.raises(ValueError, match='warmup_steps must be a non-negative integer'):
        StepProfiler().discard_warmup(warmup_steps)


FACTORY = '''
from wetrain import Experiment

def build():
    exp = Experiment('base').optimizer('sgd', learning_rate=.1).goal(max_steps=3)
    def step(ctx):
        name = ctx.runtime.experiment_name
        if name == 'fail_first' or (name == 'fail_late' and ctx.state.step == 2):
            raise RuntimeError('injected training failure')
        metrics = {'loss': 1.}
        if name != 'no_timing':
            metrics['step_latency_ms'] = (0. if name == 'zero' else float('nan') if name == 'nonfinite'
                                          else .01 if name == 'fail_late' else 10.)
        return {'metrics': metrics}
    return exp, step
'''


def benchmark(
    tmp_path,
    capsys,
    names,
    *,
    json_mode=True,
    source=FACTORY,
    warmup_steps=0,
    configs=None,
):
    factory = tmp_path / 'factory.py'
    factory.write_text(source)
    config = tmp_path / 'configs.json'
    config.write_text(json.dumps(configs if configs is not None else [{'name': name} for name in names]))
    output = tmp_path / 'raw.json'
    args = ['harness', 'benchmark', '--factory', f'{factory}:build', '--config', str(config),
            '--root', str(tmp_path), '--output', str(output), '--warmup-steps', str(warmup_steps)]
    if json_mode:
        args.append('--json')
    code = main(args)
    stdout = capsys.readouterr().out
    return code, json.loads(stdout) if json_mode else stdout, json.loads(output.read_text())


def test_real_cli_preserves_training_status_samples_and_config_identity(tmp_path, capsys):
    names = ['fail_first', 'working', 'fail_late', 'no_timing', 'zero', 'nonfinite']
    code, comparison, raw = benchmark(tmp_path, capsys, names)
    assert code == 0 and comparison['winner'] == 1
    assert [c['eligible'] for c in comparison['configs']] == [False, True, False, False, False, False]
    assert comparison['configs'][0]['mean_total_ms'] is None
    assert comparison['configs'][0]['steps'] == 0
    assert comparison['configs'][2]['steps'] == 1  # failure after a genuine timing sample
    for i, name in enumerate(names):
        manifest = json.loads((tmp_path / name / 'manifest.json').read_text())
        assert comparison['configs'][i]['status'] == raw[i]['report']['status'] == manifest['status']
        assert comparison['configs'][i]['config'] == {'name': name}
    assert 'injected training failure' in comparison['configs'][0]['execution_error']
    assert raw[5]['report']['rejected_samples']


def test_cli_applies_same_warmup_boundary_and_reports_work_budget(tmp_path, capsys):
    code, comparison, raw = benchmark(tmp_path, capsys, ['working'], warmup_steps=1)

    assert code == 0
    assert comparison['configs'][0]['training_steps'] == 3
    assert comparison['configs'][0]['warmup_steps'] == 1
    assert comparison['configs'][0]['steps'] == 2
    report = raw[0]['report']
    assert report['measurement_basis'] == 'per_step_latency'
    assert [item['step'] for item in report['records']] == [2, 3]


def test_cli_refuses_to_rank_configs_with_different_training_budgets(tmp_path, capsys):
    code, comparison, _raw = benchmark(
        tmp_path,
        capsys,
        [],
        configs=[{'name': 'short', 'max_steps': 2}, {'name': 'long', 'max_steps': 3}],
    )

    assert code == 2
    assert comparison['winner'] is None
    assert all(not config['eligible'] for config in comparison['configs'])
    assert all(
        'equal or known training-step budgets' in config['exclusion_reason']
        for config in comparison['configs']
    )


@pytest.mark.parametrize('subcommand', ['profile', 'benchmark'])
def test_cli_rejects_negative_warmup_steps(subcommand):
    arguments = ['harness', subcommand, '--factory', 'unused:factory', '--warmup-steps', '-1']
    if subcommand == 'benchmark':
        arguments.extend(['--config', 'unused.json'])

    with pytest.raises(SystemExit, match='--warmup-steps must be a non-negative integer'):
        main(arguments)


@pytest.mark.parametrize('names', [[], ['fail_first'], ['no_timing', 'zero', 'nonfinite']])
def test_cli_with_no_eligible_configs_returns_failure_without_a_winner(tmp_path, capsys, names):
    code, comparison, raw = benchmark(tmp_path, capsys, names)
    assert code == 2
    assert comparison['winner'] is None and not comparison['recommendations']
    assert len(raw) == len(names)


def test_text_table_uses_na_for_missing_measurements_and_explains_exclusions(tmp_path, capsys):
    code, table, _ = benchmark(tmp_path, capsys, ['fail_first', 'working'], json_mode=False)
    assert code == 0
    assert '| 0 | N/A | N/A |' in table
    assert '**{"name": "working"}**' in table
    assert 'status=\'failed\'' in table
    assert 'Excluded configurations:' in table


@pytest.mark.parametrize('name', ['fail_first', 'no_timing', 'zero', 'working'])
def test_profile_cli_exit_code_matches_profile_eligibility(tmp_path, capsys, name):
    factory = tmp_path / 'profile.py'
    factory.write_text(FACTORY)
    output = tmp_path / 'profile.json'
    code = main(['harness', 'profile', '--factory', f'{factory}:build', '--root', str(tmp_path),
                 '--name', name, '--json', '--output', str(output)])
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if name == 'working' else 2)
    assert report == json.loads(output.read_text())
    assert HarnessReporter.comparison_summary([report])['winner'] == (0 if name == 'working' else None)


def test_factory_failure_is_recorded_and_other_candidates_still_run(tmp_path, capsys):
    source = FACTORY.replace('def build():', f"""from pathlib import Path

def build():
    marker = Path({str(tmp_path / 'first-call')!r})
    if not marker.exists():
        marker.touch()
        raise RuntimeError('setup unavailable')""")
    code, comparison, raw = benchmark(tmp_path, capsys, ['setup', 'working'], source=source)
    assert code == 0 and comparison['winner'] == 1
    assert 'setup unavailable' in raw[0]['report']['execution_error']


def test_callback_export_carries_failure_status_and_rejected_samples(tmp_path):
    output = tmp_path / 'callback.json'
    callback = ProfilingCallback(export_path=str(output))
    state = TrainingState(status='failed', diagnostics={'latency_breakdown': {'total_ms': float('nan')}})
    context = CallbackContext(state=state, graph=Graph(), event_log=EventLog(), step=1)
    callback.on_step_end(context)
    callback.on_train_end(context)
    report = json.loads(output.read_text())
    assert report['status'] == 'failed' and report['rejected_samples']
    assert HarnessReporter.comparison_summary([report])['winner'] is None


def test_real_torch_parameter_updates_and_partial_failure_are_not_speed_winners(tmp_path, capsys):
    pytest.importorskip('torch')
    source = f'''
import json
from pathlib import Path
from time import perf_counter
import torch
from wetrain import Experiment

def build():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    exp = Experiment('base').optimizer('sgd', learning_rate=.1).goal(max_steps=3)
    def step(ctx):
        name = ctx.runtime.experiment_name
        if name == 'fail_late' and ctx.state.step == 2:
            raise RuntimeError('real training interrupted')
        start = perf_counter()
        optimizer.zero_grad()
        loss = model(torch.ones(1, 1)).square().mean()
        loss.backward()
        optimizer.step()
        elapsed = (perf_counter() - start) * 1000.
        trace = Path({str(tmp_path)!r}) / (name + '-weights.jsonl')
        with trace.open('a') as stream:
            stream.write(json.dumps(model.weight.item()) + '\\n')
        return {{'metrics': {{'loss': loss.item(), 'step_latency_ms': elapsed}}}}
    return exp, step
'''
    code, comparison, _ = benchmark(tmp_path, capsys, ['fail_late', 'working'], source=source)
    assert code == 0 and comparison['winner'] == 1
    assert comparison['configs'][0]['status'] == 'failed'
    assert comparison['configs'][0]['steps'] == 1
    assert comparison['configs'][1]['steps'] == 3
    assert comparison['configs'][1]['mean_total_ms'] > 0
    weights = [json.loads(line) for line in (tmp_path / 'working-weights.jsonl').read_text().splitlines()]
    assert weights == pytest.approx([.8, .64, .512])


def test_profiling_failure_preserves_training_status_and_does_not_abort_other_configs(tmp_path, capsys, monkeypatch):
    from wetrain.cli import handlers
    extract = handlers._extract_harness_records
    calls = []

    def broken_once(result):
        calls.append(result.state.status)
        if len(calls) == 1:
            raise ValueError('cannot decode timing record')
        return extract(result)

    monkeypatch.setattr(handlers, '_extract_harness_records', broken_once)
    code, comparison, raw = benchmark(tmp_path, capsys, ['profile_error', 'working'])
    assert code == 0 and comparison['winner'] == 1
    assert raw[0]['report']['status'] == 'max_steps_reached'
    assert 'cannot decode timing record' in comparison['configs'][0]['profiling_error']
    assert comparison['configs'][0]['exclusion_reason'] == 'profiling failed'


def test_tracking_callback_does_not_turn_boolean_latency_into_a_real_measurement():
    from unittest.mock import MagicMock

    from wetrain.core.callback import TrackingCallback
    hub = MagicMock()
    state = TrainingState(status='max_steps_reached', diagnostics={'latency_breakdown': {}})
    state.history = {'metrics.step_latency_ms': [(1, True)]}
    context = CallbackContext(state=state, graph=Graph(), event_log=EventLog(), step=1)
    TrackingCallback(hub).on_train_end(context)
    emitted = {key: value for call in hub.log_scalars.call_args_list for key, value in call.args[0].items()}
    assert 'harness/summary_mean_total_ms' not in emitted
    assert emitted['harness/valid_sample_count'] == 0.
    assert emitted['harness/rejected_sample_count'] == 1.
