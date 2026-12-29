"""Trial selection must preserve metric identity, validity and completion status."""
from __future__ import annotations

import copy
import json

import pytest

from wetrain import (
    AutoResearchLoop,
    ResearchProposal,
    ResearchQuestion,
    ResearchRunResult,
    research_report_from_search_result,
)
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph
from wetrain.core.runtime_types import RuntimeResult
from wetrain.core.state import TrainingState
from wetrain.integrations import ForeignTrialConfig, run_foreign_autotrain
from wetrain.ops.search import SearchResult, SearchRunResult
from wetrain.research import coerce_run_result


def proposal(name):
    return ResearchProposal.from_variant(proposal_id=name, variant={'trial': name}, hypothesis=name)


def foreign(payloads, *, metric='accuracy', direction='max'):
    return run_foreign_autotrain(
        question='Compare the declared metric', primary_metric=metric, direction=direction,
        trials=[ForeignTrialConfig(name, {'trial': name}) for name in payloads],
        launch=lambda params: payloads[params['trial']],
    )


@pytest.mark.parametrize(('metric', 'direction', 'good', 'wrong'), [
    ('accuracy', 'max', .9, 2.), ('perplexity', 'min', 8., .01),
    ('metrics/mAP50(B)', 'max', .8, 5.), ('reward', 'max', -1., 0.),
])
def test_missing_target_never_substitutes_loss(metric, direction, good, wrong):
    report = foreign({'valid': {'metrics': {metric: good}}, 'loss-only': {'metrics': {'loss': wrong}}},
                     metric=metric, direction=direction)
    assert report.best_run.proposal_id == 'valid'
    assert report.runs[1].metric is None
    assert report.runs[1].status == 'completed'
    payload = report.to_dict()
    assert payload['selection_exclusions'][0]['proposal_id'] == 'loss-only'
    assert report.finding.evidence == [f'valid: metric={good}']
    assert report.finding.confidence == 'low'
    assert len([edge for edge in report.memory_graph().edges if edge.relation == 'selected_best']) == 1


@pytest.mark.parametrize(('payload', 'expected'), [
    ({'metric': .7, 'accuracy': .8, 'metrics': {'accuracy': .9}}, .7),
    ({'accuracy': .8, 'metrics': {'accuracy': .9}}, .8),
    ({'metrics': {'accuracy': .9}}, .9),
    ({'metric': None, 'accuracy': .8}, None),
    ({'accuracy': 'bad', 'metrics': {'accuracy': .9}}, None),
    ({'metrics': {'accuracy': None, 'loss': 5.}}, None),
    ({'metrics': {'loss': 0.}}, None),
    ({'metrics': []}, None),
    ({'metric': 0.}, 0.),
])
def test_foreign_and_generic_mapping_resolution_agree_without_mutating_input(payload, expected):
    before = copy.deepcopy(payload)
    direct = coerce_run_result(payload, proposal=proposal('x'), question=ResearchQuestion('x', primary_metric='accuracy'))
    report = foreign({'x': payload})
    assert direct.metric == report.runs[0].metric == expected
    assert payload == before
    assert report.passed is (expected is not None)


@pytest.mark.parametrize('invalid', [True, False, '1.0', None, float('nan'), float('inf'), -float('inf'), 10 ** 400])
@pytest.mark.parametrize('direction', ['min', 'max'])
def test_invalid_objective_values_never_win(invalid, direction):
    report = foreign({'invalid': {'metric': invalid}, 'valid': {'metric': 0.}}, direction=direction)
    assert report.best_run.proposal_id == 'valid'
    assert report.runs[0].metric is None
    assert len(report.to_dict()['selection_exclusions']) == 1


@pytest.mark.parametrize('invalid', [True, float('nan'), float('inf'), 10 ** 400])
def test_scalar_launcher_values_are_validated_without_bool_or_overflow_coercion(invalid):
    report = foreign({'invalid': invalid})
    assert report.passed is False
    assert report.best_run is None
    assert report.runs[0].metric is None
    assert report.runs[0].status == 'completed'
    assert not report.finding.evidence
    assert not any(edge.relation == 'selected_best' for edge in report.memory_graph().edges)


@pytest.mark.parametrize('status', ['failed', 'error', 'running', 'initialized', 'pending',
                                    'cancelled', 'aborted', 'timeout', 'custom-success', 'stopped_by_operator'])
def test_unfinished_and_failed_trials_are_excluded_from_selection_and_evidence(status):
    report = foreign({'bad': {'metric': 100., 'status': status}, 'good': {'metric': .9}})
    assert report.best_run.proposal_id == 'good'
    assert report.runs[0].status == status
    assert report.finding.evidence == ['good: metric=0.9']
    assert status in report.to_dict()['selection_exclusions'][0]['reason']


@pytest.mark.parametrize('status', ['completed', 'goal_reached', 'max_steps_reached', 'stopped'])
def test_supported_terminal_states_keep_valid_results(status):
    report = foreign({'zero': {'metric': 0., 'status': status}})
    assert report.passed
    assert report.best_run.metric == 0.
    assert report.to_dict()['selection_exclusions'] == []


@pytest.mark.parametrize('selection', ['metric', 'best_metric', 'metadata.score', 'metadata:score', 'score'])
def test_context_target_finding_report_and_memory_share_candidate_eligibility(tmp_path, selection):
    question = ResearchQuestion('max score', primary_metric='accuracy', direction='max', target=.95,
                                selection_metric=selection)
    contexts = []

    def raw(name, status, value):
        return ResearchRunResult(name, name, {'trial': name}, value, status,
                                 best_metric=value, metadata={'score': value})

    values = {'failed': raw('failed', 'failed', 100.), 'nonfinite': raw('nonfinite', 'completed', float('inf')),
              'valid': raw('valid', 'completed', .9), 'refined': raw('refined', 'completed', .96)}

    def generate(context):
        contexts.append(context)
        return [proposal('refined')]

    report = AutoResearchLoop(question=question, initial_proposals=[proposal(key) for key in list(values)[:3]],
                              runner=lambda p: values[p.id], proposal_generator=generate,
                              max_rounds=3, output_dir=tmp_path).run()
    assert report.rounds_completed == 2
    assert len(contexts) == 1
    assert contexts[0].best_run.proposal_id == 'valid'
    assert len(contexts[0].completed_runs) == 3  # invalid observations remain inspectable
    assert report.best_run.proposal_id == report.finding.best_proposal_id == 'refined'
    assert len(report.finding.evidence) == 2
    payload = json.loads(report.report_path.read_text())
    assert payload['summary']['target_reached'] is True
    assert {item['proposal_id'] for item in payload['selection_exclusions']} == {'failed', 'nonfinite'}
    graph = json.loads(report.graph_path.read_text())
    selected = [edge for edge in graph['edges'] if edge['relation'] == 'selected_best']
    assert len(selected) == 1
    assert selected[0]['target'].endswith(':refined')


def test_all_invalid_trials_continue_to_next_round_instead_of_claiming_target():
    contexts = []

    def generate(context):
        contexts.append(context)
        return [proposal('valid')]

    report = AutoResearchLoop(
        question=ResearchQuestion('accuracy', primary_metric='accuracy', direction='max', target=.9),
        initial_proposals=[proposal('missing')], proposal_generator=generate, max_rounds=2,
        runner=lambda p: {'metrics': {'loss': 100.}} if p.id == 'missing' else {'metrics': {'accuracy': .95}},
    ).run()
    assert contexts[0].best_run is None
    assert report.rounds_completed == 2
    assert report.best_run.proposal_id == 'valid'


def test_search_conversion_rejects_metric_relabeling_and_filters_failed_evidence():
    def run(name, status, value):
        state = TrainingState(status=status, metrics={'accuracy': value})
        return SearchRunResult(name, {'trial': name}, RuntimeResult(state, Graph(), EventLog()), value)

    search = SearchResult('accuracy', 'max', [run('bad', 'failed', 100.), run('good', 'completed', .9)])
    report = research_report_from_search_result(ResearchQuestion('accuracy', primary_metric='accuracy', direction='max'), search)
    assert report.best_run.proposal_id == 'good'
    assert report.finding.evidence == ['good: metric=0.9']
    assert len(report.to_dict()['selection_exclusions']) == 1
    with pytest.raises(ValueError, match='cannot be relabeled'):
        research_report_from_search_result(ResearchQuestion('loss'), search)


def test_real_foreign_torch_trials_select_accuracy_and_preserve_failures():
    torch = pytest.importorskip('torch')
    updates = {}

    def launch(params):
        name = params['trial']
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-5.], [5.]]))
        initial = model.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=5. if name == 'valid' else .001)
        inputs, labels = torch.tensor([[1.], [-1.]]), torch.tensor([0, 1])
        for _ in range(2):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(inputs), labels)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(inputs)
            metrics = {'loss': torch.nn.functional.cross_entropy(logits, labels).item()}
            if name == 'valid':
                metrics['accuracy'] = (logits.argmax(dim=1) == labels).float().mean().item()
        updates[name] = not torch.equal(initial, model.weight)
        if name == 'failed':
            raise RuntimeError('external evaluation failed after training')
        return {'metrics': metrics, 'status': 'completed'}

    report = run_foreign_autotrain(
        question='Which trained classifier has the best validation accuracy?',
        primary_metric='accuracy', direction='max', launch=launch,
        trials=[ForeignTrialConfig(name, {'trial': name}) for name in ('missing', 'valid', 'failed')],
    )
    assert all(updates.values()) and len(updates) == 3
    assert report.best_run.proposal_id == 'valid'
    assert report.best_run.metric == 1.
    assert report.runs[0].metric is None
    assert report.runs[2].status == 'failed'
    assert 'external evaluation failed' in report.runs[2].metadata['exception']
    assert report.finding.evidence == ['valid: metric=1.0']
    assert len(report.to_dict()['selection_exclusions']) == 2
