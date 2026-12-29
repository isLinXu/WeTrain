"""Preview must not consume live policy, governance or input state."""
from __future__ import annotations

import copy
import threading
from collections import deque

import pytest

from wetrain import (
    AdaptiveLRAgent,
    AgentDecision,
    AgentSandbox,
    BaseAgent,
    Experiment,
    HumanSupervisor,
    InterventionPolicy,
    SandboxCloneError,
    StageMachineAgent,
    TrainingState,
)
from wetrain.agents import AgentPolicyAdapter, LLMAdvisorAgent
from wetrain.governance._sandbox_clone import StateCloner
from wetrain.orchestration.agent_shared import AgentSnapshot, SharedAgentBus
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent


def experiment(tmp_path, *, torch_mode=False):
    if torch_mode:
        torch = pytest.importorskip('torch')
        from wetrain import TorchExperiment
        torch.manual_seed(42)
        model = torch.nn.Linear(1, 1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
            torch.tensor([[.1], [.2]]), torch.tensor([[.2], [.4]])), batch_size=2)
        exp = TorchExperiment('preview').torch(
            model=model, optimizer=torch.optim.SGD(model.parameters(), lr=1.),
            dataloader=loader, loss_fn=torch.nn.MSELoss(),
        )
    else:
        exp = (Experiment('preview').optimizer('sgd', learning_rate=1.)
               .runtime(lambda ctx: {'metrics': {'loss': 1.}}))
    return (exp.artifacts(tmp_path).goal(primary_metric='loss', direction='min', target=0., max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=10))
            .agent(StageMachineAgent(warmup_steps=5, plateau_patience=1, start_lr=0., target_lr=1.)))


@pytest.mark.parametrize('torch_mode', [False, True])
@pytest.mark.parametrize('wrapper', ['none', 'composite', 'chain'])
def test_preview_then_training_matches_training_without_preview(tmp_path, torch_mode, wrapper):
    baseline = experiment(tmp_path / 'reference', torch_mode=torch_mode)
    previewed = experiment(tmp_path / 'previewed', torch_mode=torch_mode)
    if wrapper != 'none':
        cls = CompositeAgent if wrapper == 'composite' else ChainedAgent
        baseline.agents = [cls(baseline.agents)]
        previewed.agents = [cls(previewed.agents)]
    graph_before = copy.deepcopy(previewed.graph.snapshot())
    policy_before = copy.deepcopy(previewed.intervention_policy)
    states = [{'step': step, 'metrics': {'loss': 1.}, 'learning_rate': 1.} for step in (100, 101)]
    states_before = copy.deepcopy(states)
    first = previewed.run_sandbox(states)
    second = previewed.run_sandbox(states)
    assert [a.to_dict() for a in first.actions] == [a.to_dict() for a in second.actions]
    assert previewed.graph.snapshot() == graph_before
    assert previewed.plan_bundle is None
    assert previewed.intervention_policy == policy_before
    assert states == states_before
    expected, actual = baseline.run(), previewed.run()
    assert actual.state.learning_rate == expected.state.learning_rate == .4
    assert actual.state.metrics['loss'] == expected.state.metrics['loss']
    assert actual.state.diagnostics['stage_machine'] == expected.state.diagnostics['stage_machine']
    if torch_mode:
        import torch
        for a, b in zip(previewed.torch_adapter.components.model.parameters(),
                        baseline.torch_adapter.components.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert actual.state.metrics['loss'] == expected.state.metrics['loss']


class RecordingAgent(BaseAgent):
    def __init__(self):
        self.seen = []

    def observe(self, state):
        self.seen.append(state.step)
        state.diagnostics['nested']['items'].append('preview')

    def decide(self, graph, state):
        graph.get('optimizer').config['nested']['items'].append('preview')
        return AgentDecision('adjust_learning_rate', 'preview', {'learning_rate': .05})

    def apply(self, graph, mutations, decision):
        raise AssertionError('Preview must not call apply')


@pytest.mark.parametrize('state_object', [False, True])
def test_nested_inputs_graph_supervisor_and_repeated_budget_are_isolated(tmp_path, state_object):
    agent = RecordingAgent()
    supervisor = HumanSupervisor(auto_approve=set())
    supervisor.review('existing', AgentDecision('stop_training', 'already pending'), step=3)
    exp = experiment(tmp_path)
    exp.agents = [agent]
    exp.graph.get('optimizer').config['nested'] = {'items': []}
    policy = InterventionPolicy.learning_rate(max_calls=1)
    sandbox = AgentSandbox(graph=exp.graph, goal=exp.goal_config, agents=exp.agents,
                           supervisor=supervisor, intervention_policy=policy)
    data = {'step': 10, 'metrics': {'loss': 1.}, 'diagnostics': {'nested': {'items': []}}}
    state = TrainingState(**data) if state_object else data
    before = copy.deepcopy(state.to_dict() if state_object else state)
    for _ in range(2):
        result = sandbox.run([state])
        assert result.actions[0].blocked_by == 'supervisor'
        review = next(event.payload['request'] for event in result.events.events if event.kind == 'sandbox_review')
        assert review['step'] == 10
        assert review['id'] == 'rev-0002'
        result.final_state.diagnostics['nested']['items'].append('edited result')
        assert (state.to_dict() if state_object else state) == before
    assert agent.seen == []
    assert exp.graph.get('optimizer').config['nested']['items'] == []
    assert supervisor._counter == 1
    assert list(supervisor.pending_reviews) == ['rev-0001']
    sandbox.supervisor = None
    for _ in range(2):
        result = sandbox.run([state, state])
        assert [a.allowed for a in result.actions] == [True, False]
        assert sandbox.tracker.counts == {'adjust_learning_rate': 1}


@pytest.mark.parametrize('where', ['plan', 'observe', 'decide', 'review'])
def test_failure_does_not_require_restoring_live_objects(tmp_path, where):
    class FailureAgent(BaseAgent):
        def __init__(self):
            self.effects = []

        def plan(self, goal):
            self.effects.append('plan')
            goal.target = 55.
            if where == 'plan':
                raise RuntimeError('injected failure')
            return super().plan(goal)

        def observe(self, state):
            self.effects.append('observe')
            state.diagnostics['changed'] = True
            if where == 'observe':
                raise RuntimeError('injected failure')

        def decide(self, graph, state):
            graph.mutate_node('optimizer', learning_rate=99.)
            if where == 'decide':
                raise RuntimeError('injected failure')
            return AgentDecision('adjust_learning_rate', 'x', {'learning_rate': .1})

    class FailureSupervisor(HumanSupervisor):
        def review(self, name, decision, *, step=0):
            super().review(name, decision, step=step)
            raise RuntimeError('injected failure')

    exp = experiment(tmp_path)
    agent = FailureAgent()
    exp.agents = [agent]
    exp.supervisor_policy = FailureSupervisor(auto_approve=set()) if where == 'review' else None
    state = {'step': 1, 'metrics': {'loss': 1.}}
    graph_before = copy.deepcopy(exp.graph.snapshot())
    with pytest.raises(RuntimeError, match='injected failure'):
        exp.run_sandbox([state])
    assert agent.effects == []
    assert exp.graph.snapshot() == graph_before
    assert exp.goal_config.target == 0.
    assert exp.plan_bundle is None
    assert 'diagnostics' not in state
    if exp.supervisor_policy:
        assert exp.supervisor_policy._counter == 0
        assert not exp.supervisor_policy.pending_reviews


@pytest.mark.parametrize('kind', ['lock', 'callback', 'copy_hook'])
def test_opaque_state_is_rejected_before_any_agent_hook(tmp_path, kind):
    class Unsafe:
        def __deepcopy__(self, memo):
            raise AssertionError('Must not invoke arbitrary deepcopy')

    agent = RecordingAgent()
    other = BaseAgent()
    other.resource = {'lock': threading.Lock(), 'callback': lambda: None, 'copy_hook': Unsafe()}[kind]
    exp = experiment(tmp_path)
    exp.agents = [agent, other]
    with pytest.raises(SandboxCloneError, match='clone_factories'):
        exp.run_sandbox([{'step': 1}])
    assert agent.seen == []
    assert exp.plan_bundle is None


@pytest.mark.parametrize('shared', ['self', 'nested', 'slot'])
def test_factory_cannot_return_live_mutable_state(tmp_path, shared):
    class Resource:
        __slots__ = ('values',)
        def __init__(self):
            self.values = []
    resource = Resource()
    agent = BaseAgent()
    agent.resource = resource
    exp = experiment(tmp_path)
    exp.agents = [agent]

    def factory(source):
        if shared == 'self':
            return source
        clone = Resource()
        clone.values = source.values if shared == 'slot' else {'live': source.values}
        return clone

    with pytest.raises(SandboxCloneError, match='live|shares mutable'):
        exp.run_sandbox([], clone_factories={Resource: factory})


def test_explicit_offline_client_factory_rebinds_agent_methods(tmp_path):
    class Client:
        def __init__(self):
            self.calls = 0
        def complete_json(self, messages, *, temperature=0.):
            self.calls += 1
            return {'action': 'adjust_learning_rate', 'learning_rate': .5, 'reason': 'offline'}
    live = Client()
    agent = LLMAdvisorAgent(client=live, retry_base_delay=0.)
    exp = experiment(tmp_path)
    exp.agents = [agent]
    with pytest.raises(SandboxCloneError, match='client'):
        exp.run_sandbox([{'step': 1, 'learning_rate': 1.}])
    previews = []
    def factory(source):
        clone = Client()
        previews.append(clone)
        return clone
    for _ in range(2):
        result = exp.run_sandbox([{'step': 1, 'learning_rate': 1.}], clone_factories={Client: factory})
        assert result.actions[0].payload['learning_rate'] == .5
    assert live.calls == 0
    assert [client.calls for client in previews] == [1, 1]
    assert agent._last_decision_step is None
    assert agent._validators['adjust_learning_rate'].__self__ is agent


def test_aliases_slots_cycles_and_policy_backreference_are_preserved():
    class SlottedAgent(BaseAgent):
        __slots__ = ('buffer',)
    child = SlottedAgent()
    child.buffer = deque([1, 2], maxlen=3)
    policy = AgentPolicyAdapter(child)
    chain = ChainedAgent([child, child])
    cloned = StateCloner().isolated(chain)
    assert cloned.children[0] is cloned.children[1]
    assert cloned.children[0]._policy_adapter.agent is cloned.children[0]
    cloned.children[0].buffer.append(3)
    assert list(child.buffer) == [1, 2]
    assert policy.agent is child
    cycle = []
    value = (cycle,)
    cycle.append(value)
    copied = StateCloner().isolated(value)
    assert copied[0][0] is copied


def test_live_shared_bus_view_is_copied_with_its_backing_state():
    bus = SharedAgentBus()
    bus.begin_step(1)
    bus.publish(AgentSnapshot.from_payload(agent_name='source', topic='custom', step=1, payload={'value': [1]}))
    agent = BaseAgent()
    agent.receive_shared_state(bus.as_readonly())
    cloned = StateCloner().isolated(agent)
    bus.begin_step(2)
    assert cloned._shared_state.get('custom').step == 1
    assert agent._shared_state.get('custom') is None


def test_mutable_class_state_requires_explicit_factory(tmp_path):
    class ClassStateAgent(BaseAgent):
        records = []
    exp = experiment(tmp_path)
    exp.agents = [ClassStateAgent()]
    with pytest.raises(SandboxCloneError, match='Mutable class state'):
        exp.run_sandbox([])
    assert ClassStateAgent.records == []


def test_preview_after_training_preserves_attached_policy_and_shared_state(tmp_path):
    exp = experiment(tmp_path)
    agent = exp.agents[0]
    adapter = AgentPolicyAdapter(agent)
    result = exp.run()
    policy_before = copy.deepcopy(adapter.to_dict())
    shared_before = copy.deepcopy(dict(agent._shared_state.view()))
    phase_before = agent.phase
    graph_before = copy.deepcopy(exp.graph.snapshot())
    plan = exp.plan_bundle
    exp.run_sandbox([result.state.to_dict()])
    assert exp.plan_bundle is plan
    assert exp.graph.snapshot() == graph_before
    assert agent._policy_adapter is adapter
    assert adapter.to_dict() == policy_before
    assert agent._shared_state.view() == shared_before
    assert agent.phase == phase_before


@pytest.mark.parametrize('failure', ['raise', 'wrong_type'])
def test_agent_factory_errors_are_explicit_before_planning(tmp_path, failure):
    agent = RecordingAgent()
    exp = experiment(tmp_path)
    exp.agents = [agent]

    def factory(source):
        if failure == 'raise':
            raise RuntimeError('resource unavailable')
        return object()

    with pytest.raises(SandboxCloneError, match='factory') as error:
        exp.run_sandbox([], clone_factories={RecordingAgent: factory})
    if failure == 'raise':
        assert isinstance(error.value.__cause__, RuntimeError)
    assert not agent.seen
    assert exp.plan_bundle is None


def test_preview_action_payloads_are_point_in_time_snapshots(tmp_path):
    class ReusingAgent(BaseAgent):
        def __init__(self):
            self.payload = {'nested': {'steps': []}}

        def decide(self, graph, state):
            self.payload['nested']['steps'].append(state.step)
            return AgentDecision('custom', 'snapshot', self.payload)

    agent = ReusingAgent()
    exp = experiment(tmp_path)
    exp.agents = [agent]
    result = exp.run_sandbox([{'step': 1}, {'step': 2}])
    assert [action.payload['nested']['steps'] for action in result.actions] == [[1], [1, 2]]
    assert agent.payload == {'nested': {'steps': []}}


def test_sandbox_passes_maximize_goal_to_goal_aware_agent(tmp_path):
    exp = (
        Experiment('goal-aware-sandbox')
        .artifacts(tmp_path)
        .optimizer('sgd', learning_rate=0.1)
        .goal(primary_metric='reward', direction='max', target=None, max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-4, max_lr=1.0))
        .agent(AdaptiveLRAgent(
            patience=2,
            reduce_factor=0.5,
            min_delta=0.0,
            metric=None,
            direction=None,
            window=3,
        ))
    )

    result = exp.run_sandbox([
        {'step': 1, 'metrics': {'reward': 0.3}, 'learning_rate': 0.1},
        {'step': 2, 'metrics': {'reward': 0.2}, 'learning_rate': 0.1},
        {'step': 3, 'metrics': {'reward': 0.1}, 'learning_rate': 0.1},
    ])

    assert len(result.actions) == 1
    assert result.actions[0].action == 'adjust_learning_rate'
    assert result.actions[0].payload['learning_rate'] == pytest.approx(0.05)
