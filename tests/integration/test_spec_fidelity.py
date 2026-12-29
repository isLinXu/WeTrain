"""Public JSON roundtrips must preserve supported training semantics."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.torch]

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

from wetrain import (
    AdaptiveLRAgent,
    AgentPolicyAdapter,
    BaseAgent,
    ChainedAgent,
    CompositeAgent,
    CurriculumAgent,
    EarlyStoppingAgent,
    EntropyCollapseAgent,
    ExponentialSmoothingLRAgent,
    FreezeModuleAgent,
    GradientClipAgent,
    GradientExplosionGuard,
    GradientHealthAgent,
    GradientNoiseScaleAgent,
    HardSampleMiningAgent,
    InjectLoRAAgent,
    InterventionPolicy,
    KLDivergenceGuard,
    LossSpikeRollbackAgent,
    MemoryAgent,
    MultivariateCovarianceAgent,
    PlateauLRDecayAgent,
    RecoveryAgent,
    RemoveLoRAAgent,
    ReportAgent,
    RewardCollapseRollbackAgent,
    SchedulerGammaAgent,
    SharedPhaseAwareLRAgent,
    StageMachineAgent,
    SwitchOptimizerAgent,
    TorchExecutionSpec,
    TorchExperiment,
    UnfreezeModuleAgent,
    WarmupLRAgent,
    build_components_from_spec,
    experiment_from_spec,
    run_spec,
)


def experiment(model, loader, tmp_path):
    return (
        TorchExperiment("fidelity")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            dataloader=loader,
            loss_fn=nn.MSELoss(),
            device="cpu",
        )
        .goal(primary_metric="loss", direction="min", max_steps=1)
    )


def roundtrip(exp, tmp_path):
    return TorchExecutionSpec.from_json(exp.export_execution_spec().to_json(tmp_path / "spec.json"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_model_dtype_and_precision_survive_json_and_training(dtype, tmp_path):
    model = nn.Linear(1, 1).to(dtype)
    with torch.no_grad():
        model.weight.fill_(1 + 2**-40)
        model.bias.zero_()
    x = torch.tensor([[1.0], [2.0]], dtype=dtype)
    exp = experiment(model, DataLoader(TensorDataset(x, x), batch_size=2), tmp_path)
    spec = roundtrip(exp, tmp_path)
    rebuilt = build_components_from_spec(spec)
    assert rebuilt.model.weight.dtype == dtype
    assert torch.equal(rebuilt.model.weight, model.weight)
    assert exp.run().state.status == "max_steps_reached"
    spec.experiment_name = "rebuilt"
    assert run_spec(spec).state.status == "max_steps_reached"


def test_mixed_dtype_parameters_and_integer_buffers_survive_json(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2).double(), nn.BatchNorm2d(2).float())
    model[1].num_batches_tracked.fill_(7)
    x = torch.ones(2, 2)
    exp = experiment(model, DataLoader(TensorDataset(x, x)), tmp_path)
    rebuilt = build_components_from_spec(roundtrip(exp, tmp_path)).model
    for name, original in model.state_dict().items():
        actual = rebuilt.state_dict()[name]
        assert actual.dtype == original.dtype, name
        assert torch.equal(actual, original), name


def test_legacy_list_model_state_remains_loadable(tmp_path):
    model = nn.Linear(1, 1)
    x = torch.ones(2, 1)
    spec = experiment(model, DataLoader(TensorDataset(x, x)), tmp_path).export_execution_spec()
    spec.model.state_dict = {key: value.tolist() for key, value in model.state_dict().items()}
    payload = spec.to_dict()
    payload["dataset"].pop("drop_last")  # Old specs do not have this field.
    rebuilt = build_components_from_spec(TorchExecutionSpec.from_dict(payload))
    assert torch.equal(rebuilt.model.weight, model.weight)
    assert not rebuilt.dataloader.drop_last


def test_agent_configuration_and_governance_survive_json_roundtrip(tmp_path):
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    )
    exp.agent(AdaptiveLRAgent(patience=2, reduce_factor=0.25, window=3))
    policy = InterventionPolicy.learning_rate(
        max_calls=2,
        cooldown_steps=1,
        min_lr=1e-5,
        max_lr=0.1,
        max_relative_change=0.5,
    )
    exp.interventions(policy)

    rebuilt = experiment_from_spec(roundtrip(exp, tmp_path))

    assert len(rebuilt.agents) == 1
    assert type(rebuilt.agents[0]) is AdaptiveLRAgent
    assert rebuilt.agents[0].checkpoint_config() == exp.agents[0].checkpoint_config()
    assert rebuilt.intervention_policy is not None
    assert rebuilt.intervention_policy.to_dict() == policy.to_dict()


def test_execution_spec_rejects_custom_agent_before_spawn(tmp_path):
    class LocalAgent(BaseAgent):
        pass

    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).agent(LocalAgent())

    with pytest.raises(ValueError, match="register a TorchAgentCodec"):
        exp.export_execution_spec()


@pytest.mark.parametrize(
    "agent_factory",
    [
        pytest.param(lambda: AdaptiveLRAgent(patience=2), id="adaptive-lr"),
        pytest.param(lambda: CurriculumAgent(trigger_loss=0.5, difficulty_scale=0.5), id="curriculum"),
        pytest.param(lambda: EarlyStoppingAgent(patience=2), id="early-stopping"),
        pytest.param(lambda: EntropyCollapseAgent(), id="entropy-collapse"),
        pytest.param(lambda: ExponentialSmoothingLRAgent(), id="exponential-smoothing"),
        pytest.param(lambda: FreezeModuleAgent(["0"], loss_threshold=0.5), id="freeze-module"),
        pytest.param(lambda: GradientClipAgent(max_norm=1.0), id="gradient-clip"),
        pytest.param(lambda: GradientExplosionGuard(max_trend=1.0), id="gradient-explosion"),
        pytest.param(lambda: GradientHealthAgent(max_gradient_norm=1.0), id="gradient-health"),
        pytest.param(lambda: GradientNoiseScaleAgent(), id="gradient-noise-scale"),
        pytest.param(lambda: HardSampleMiningAgent(trigger_loss=0.5, hard_sample_weight=2.0), id="hard-sample"),
        pytest.param(lambda: InjectLoRAAgent(["0"], loss_threshold=0.5), id="inject-lora"),
        pytest.param(lambda: KLDivergenceGuard(max_kl=0.2), id="kl-divergence"),
        pytest.param(lambda: LossSpikeRollbackAgent(spike_threshold=2.0), id="loss-spike-rollback"),
        pytest.param(lambda: MemoryAgent(), id="memory"),
        pytest.param(lambda: MultivariateCovarianceAgent(), id="multivariate-covariance"),
        pytest.param(lambda: PlateauLRDecayAgent(), id="plateau-lr-decay"),
        pytest.param(lambda: RemoveLoRAAgent(["0"], loss_threshold=0.5), id="remove-lora"),
        pytest.param(lambda: RecoveryAgent(), id="recovery"),
        pytest.param(lambda: ReportAgent(), id="report"),
        pytest.param(lambda: RewardCollapseRollbackAgent(), id="reward-collapse-rollback"),
        pytest.param(lambda: SchedulerGammaAgent(trigger_loss=0.5, gamma=0.9), id="scheduler-gamma"),
        pytest.param(lambda: SharedPhaseAwareLRAgent(), id="shared-phase-aware-lr"),
        pytest.param(lambda: StageMachineAgent(plateau_patience=2), id="stage-machine"),
        pytest.param(
            lambda: SwitchOptimizerAgent(
                target_optimizer="SGD", trigger_loss=0.5, learning_rate=0.01, momentum=0.9
            ),
            id="switch-optimizer",
        ),
        pytest.param(lambda: UnfreezeModuleAgent(["0"], loss_threshold=0.5), id="unfreeze-module"),
        pytest.param(lambda: WarmupLRAgent(warmup_steps=4), id="warmup-lr"),
    ],
)
def test_builtin_agent_configurations_survive_execution_spec(agent_factory, tmp_path):
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).agent(agent_factory())

    rebuilt = experiment_from_spec(roundtrip(exp, tmp_path))

    assert len(rebuilt.agents) == 1
    assert type(rebuilt.agents[0]) is type(exp.agents[0])
    assert rebuilt.agents[0].checkpoint_config() == exp.agents[0].checkpoint_config()


@pytest.mark.parametrize(
    "agent_factory",
    [
        pytest.param(
            lambda: CompositeAgent(
                [AdaptiveLRAgent(patience=2), ReportAgent()],
                name="adaptive-or-report",
            ),
            id="composite",
        ),
        pytest.param(
            lambda: ChainedAgent(
                [AdaptiveLRAgent(patience=3), GradientClipAgent(max_norm=1.0)],
                name="lr-and-clipping",
            ),
            id="chained",
        ),
        pytest.param(
            lambda: CompositeAgent(
                [
                    ChainedAgent(
                        [AdaptiveLRAgent(patience=4), ReportAgent()],
                        name="inner-chain",
                    ),
                    MemoryAgent(),
                ],
                name="nested-composition",
            ),
            id="nested-composition",
        ),
    ],
)
def test_composed_agent_topology_survives_execution_spec(agent_factory, tmp_path):
    def signature(agent):
        if isinstance(agent, (CompositeAgent, ChainedAgent)):
            return (
                type(agent),
                agent.name,
                tuple(signature(child) for child in agent.children),
            )
        return type(agent), agent.checkpoint_config()

    original = agent_factory()
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).agent(original)

    rebuilt = experiment_from_spec(roundtrip(exp, tmp_path))

    assert len(rebuilt.agents) == 1
    assert signature(rebuilt.agents[0]) == signature(original)


def test_policy_adapter_static_configuration_survives_execution_spec(tmp_path):
    agent = AdaptiveLRAgent(patience=4, reduce_factor=0.4)
    AgentPolicyAdapter(
        agent,
        learning_rate=0.2,
        history_window=8,
        min_reduce_factor=0.1,
        max_reduce_factor=0.8,
        min_patience=2,
        max_patience=12,
        min_cooldown_steps=1,
        max_cooldown_steps=20,
        enable_positive_reinforcement=False,
    )
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).agent(agent).rollback(
        actions={"adjust_learning_rate", "adjust_max_grad_norm"},
        monitor_metric="loss",
        window_steps=4,
        max_regression=0.2,
        persist_watch=True,
        magnitude_guard_factor=3.0,
    )

    rebuilt = experiment_from_spec(roundtrip(exp, tmp_path))

    assert rebuilt.agents[0].checkpoint_config() == agent.checkpoint_config()
    assert rebuilt.rollback_policy is not None
    assert rebuilt.rollback_policy.to_dict() == exp.rollback_policy.to_dict()
    adapter = rebuilt.agents[0]._policy_adapter
    assert adapter.outcomes == []
    assert adapter.updates == []


def test_experiment_agent_adapt_policy_flag_survives_execution_spec(tmp_path):
    agent = AdaptiveLRAgent(patience=4, reduce_factor=0.4)
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).agent(agent, adapt_policy=True, policy_learning_rate=0.2)

    rebuilt = experiment_from_spec(roundtrip(exp, tmp_path))

    assert rebuilt.graph.get(agent.name).config["adapt_policy"] is True
    assert rebuilt.agents[0]._policy_adapter.learning_rate == 0.2


def test_execution_spec_rejects_invalid_rollback_configuration(tmp_path):
    exp = experiment(
        nn.Linear(1, 1),
        DataLoader(TensorDataset(torch.ones(4, 1), torch.ones(4, 1)), batch_size=2),
        tmp_path,
    ).rollback(window_steps=2)
    payload = exp.export_execution_spec().to_dict()
    payload["rollback_policy"]["window_steps"] = True

    with pytest.raises(ValueError, match="window_steps must be a non-negative integer"):
        TorchExecutionSpec.from_dict(payload)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_sampling_intent_and_batch_tail_survive_json(shuffle, drop_last, tmp_path):
    x = torch.arange(21, dtype=torch.float32).reshape(-1, 1)
    loader = DataLoader(TensorDataset(x, x), batch_size=4, shuffle=shuffle, drop_last=drop_last)
    spec = roundtrip(experiment(nn.Linear(1, 1), loader, tmp_path), tmp_path)
    rebuilt = build_components_from_spec(spec).dataloader
    assert type(rebuilt.sampler) is (RandomSampler if shuffle else SequentialSampler)
    assert rebuilt.drop_last == drop_last
    assert len(rebuilt) == len(loader)
    assert sum(len(batch[0]) for batch in rebuilt) == (20 if drop_last else 21)


@pytest.mark.parametrize("kind", ["weighted", "replacement", "subset", "distributed_seed"])
def test_unrepresentable_sampler_is_rejected(kind, tmp_path):
    dataset = TensorDataset(torch.ones(4, 1), torch.ones(4, 1))
    samplers = {
        "weighted": WeightedRandomSampler(torch.ones(4), 4),
        "replacement": RandomSampler(dataset, replacement=True),
        "subset": RandomSampler(dataset, num_samples=2),
        "distributed_seed": DistributedSampler(dataset, num_replicas=1, rank=0, seed=17),
    }
    loader = DataLoader(dataset, sampler=samplers[kind])
    with pytest.raises(ValueError, match="custom sampling policies"):
        experiment(nn.Linear(1, 1), loader, tmp_path).export_execution_spec()


@pytest.mark.parametrize("shuffle", [False, True])
def test_default_distributed_sampler_keeps_shuffle_intent(shuffle, tmp_path):
    dataset = TensorDataset(torch.ones(4, 1), torch.ones(4, 1))
    loader = DataLoader(dataset, sampler=DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=shuffle))
    spec = experiment(nn.Linear(1, 1), loader, tmp_path).export_execution_spec()
    assert spec.dataset.shuffle is shuffle
