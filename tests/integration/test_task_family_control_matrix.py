"""Native-update comparisons for distinct model and objective families.

These tests exercise the same foreign control protocol with real, small CPU
PyTorch updates. They demonstrate task-family independence of the control plane;
they do not certify every framework or claim LR/clipping changes improve quality.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.distributions import Categorical

from wetrain import (
    AgentDecision,
    BaseAgent,
    Experiment,
    InterventionPolicy,
    InterventionRule,
    NativeControlBinding,
    NumericLimit,
)

pytestmark = [pytest.mark.integration, pytest.mark.torch]

INITIAL_LR = 0.08
CONTROLLED_LR = 0.025
CONTROLLED_MAX_GRAD_NORM = 0.05
STEPS = 3
FAMILIES = (
    "regression",
    "classification",
    "detection",
    "sequence",
    "generation",
    "diffusion",
    "multimodal",
    "rl",
)
LossFn = Callable[[nn.Module, Any], torch.Tensor]


def _case(family: str) -> tuple[nn.Module, list[Any], LossFn]:
    torch.manual_seed(214)
    generator = torch.Generator().manual_seed(215)

    if family == "regression":
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
        batches = [
            (torch.randn(5, 4, generator=generator), torch.randn(5, 2, generator=generator))
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            inputs, targets = batch
            return nn.functional.mse_loss(net(inputs), targets)

    elif family == "classification":
        model = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=3), nn.ReLU(), nn.Flatten(), nn.Linear(12, 3)
        )
        batches = [
            (torch.randn(4, 1, 4, 4, generator=generator), torch.randint(0, 3, (4,), generator=generator))
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            images, labels = batch
            return nn.functional.cross_entropy(net(images), labels)

    elif family == "detection":
        model = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 5))
        batches = [
            (
                torch.randn(4, 6, generator=generator),
                torch.cat(
                    (
                        torch.ones(4, 1),
                        torch.rand(4, 4, generator=generator) * 0.5 + 0.25,
                    ),
                    dim=1,
                ),
            )
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            features, targets = batch
            output = net(features)
            objectness = nn.functional.binary_cross_entropy_with_logits(output[:, :1], targets[:, :1])
            boxes = nn.functional.smooth_l1_loss(output[:, 1:], targets[:, 1:])
            return objectness + boxes

    elif family == "sequence":
        class TokenPredictor(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(11, 7)
                self.projection = nn.Linear(7, 11)

            def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                return self.projection(self.embedding(tokens))

        model = TokenPredictor()
        batches = [
            (
                torch.randint(0, 11, (3, 5), generator=generator),
                torch.randint(0, 11, (3, 5), generator=generator),
            )
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            tokens, next_tokens = batch
            logits = net(tokens)
            return nn.functional.cross_entropy(logits.reshape(-1, 11), next_tokens.reshape(-1))

    elif family == "generation":
        class TinyCausalLanguageModel(nn.Module):
            vocab_size = 17

            def __init__(self) -> None:
                super().__init__()
                self.token_embedding = nn.Embedding(self.vocab_size, 12)
                self.position_embedding = nn.Embedding(16, 12)
                layer = nn.TransformerEncoderLayer(
                    d_model=12,
                    nhead=3,
                    dim_feedforward=24,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                )
                self.decoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
                self.lm_head = nn.Linear(12, self.vocab_size)

            def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                positions = torch.arange(tokens.shape[1], device=tokens.device)
                hidden = self.token_embedding(tokens) + self.position_embedding(positions)
                future_mask = torch.triu(
                    torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool, device=tokens.device),
                    diagonal=1,
                )
                return self.lm_head(self.decoder(hidden, mask=future_mask))

            @torch.no_grad()
            def generate(self, tokens: torch.Tensor, *, max_new_tokens: int) -> torch.Tensor:
                for _ in range(max_new_tokens):
                    next_token = self(tokens)[:, -1, :].argmax(dim=-1, keepdim=True)
                    tokens = torch.cat((tokens, next_token), dim=1)
                return tokens

        model = TinyCausalLanguageModel()
        sequences = [torch.randint(0, 17, (3, 7), generator=generator) for _ in range(STEPS)]
        batches = [(sequence[:, :-1], sequence[:, 1:]) for sequence in sequences]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            inputs, targets = batch
            logits = net(inputs)
            return nn.functional.cross_entropy(logits.reshape(-1, 17), targets.reshape(-1))

    elif family == "diffusion":
        class TinyNoisePredictor(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.timestep_embedding = nn.Embedding(16, 4)
                self.denoiser = nn.Sequential(
                    nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4)
                )

            def forward(self, noisy_sample: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
                time_features = self.timestep_embedding(timesteps)
                return self.denoiser(torch.cat((noisy_sample, time_features), dim=-1))

        model = TinyNoisePredictor()
        alpha_bar = torch.linspace(0.98, 0.05, 16)
        batches = [
            (
                torch.randn(6, 4, generator=generator),
                torch.randint(0, 16, (6,), generator=generator),
                torch.randn(6, 4, generator=generator),
            )
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            clean_samples, timesteps, noise = batch
            cumulative_alpha = alpha_bar[timesteps].unsqueeze(-1)
            noisy_samples = (
                cumulative_alpha.sqrt() * clean_samples
                + (1.0 - cumulative_alpha).sqrt() * noise
            )
            predicted_noise = net(noisy_samples, timesteps)
            return nn.functional.mse_loss(predicted_noise, noise)

    elif family == "multimodal":
        class ImageTextClassifier(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.image_encoder = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8, 4))
                self.text_embedding = nn.Embedding(13, 4)
                self.head = nn.Linear(8, 3)

            def forward(self, image: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
                image_features = self.image_encoder(image)
                text_features = self.text_embedding(tokens).mean(dim=1)
                return self.head(torch.cat((image_features, text_features), dim=1))

        model = ImageTextClassifier()
        batches = [
            (
                torch.randn(4, 1, 4, 4, generator=generator),
                torch.randint(0, 13, (4, 3), generator=generator),
                torch.randint(0, 3, (4,), generator=generator),
            )
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            image, tokens, labels = batch
            return nn.functional.cross_entropy(net(image, tokens), labels)

    elif family == "rl":
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
        batches = [
            (
                torch.randn(6, 4, generator=generator),
                torch.randint(0, 3, (6,), generator=generator),
                torch.tensor([-1.0, 0.5, 1.0, -0.25, 0.75, -0.5]),
            )
            for _ in range(STEPS)
        ]

        def loss_fn(net: nn.Module, batch: Any) -> torch.Tensor:
            observations, actions, advantages = batch
            policy = Categorical(logits=net(observations))
            return -(policy.log_prob(actions) * advantages).mean()

    else:
        raise ValueError(f"Unknown task family: {family}")

    return model, batches, loss_fn


def _run_native(family: str, *, controlled: bool) -> tuple[list[torch.Tensor], list[float]]:
    model, batches, loss_fn = _case(family)
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)
    learning_rates: list[float] = []
    for step, batch in enumerate(batches, start=1):
        if controlled and step == 2:
            for group in optimizer.param_groups:
                group["lr"] = CONTROLLED_LR
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
    return [parameter.detach().clone() for parameter in model.parameters()], learning_rates


def _run_foreign(
    family: str,
    tmp_path,
    *,
    controlled: bool,
) -> tuple[list[torch.Tensor], list[float], object]:
    model, batches, loss_fn = _case(family)
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)

    class ChangeLROnce(BaseAgent):
        name = "task-family-lr-probe"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify shared control at the next native update",
                    {"learning_rate": CONTROLLED_LR},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    exp = (
        Experiment(f"task-family-{family}-{'agent' if controlled else 'observe'}")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=STEPS)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=1,
                cooldown_steps=0,
                min_lr=1e-5,
                max_lr=0.2,
            )
        )
    )
    if controlled:
        exp.agent(ChangeLROnce())
    adapter = exp.foreign_adapter(optimizer=optimizer)

    learning_rates: list[float] = []
    for step, batch in enumerate(batches, start=1):
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
        result = adapter.report_step(
            {"loss": float(loss.detach())},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            run_agents=controlled,
            save_checkpoint=False,
        )
        assert result.should_stop is (step == STEPS)

    final = adapter.finish()
    return [parameter.detach().clone() for parameter in model.parameters()], learning_rates, final


def _run_native_grad_clip(
    family: str,
    *,
    clip_step: int | None,
) -> tuple[list[torch.Tensor], list[float | None]]:
    model, batches, loss_fn = _case(family)
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)
    current_max_grad_norm: float | None = None
    consumed_controls: list[float | None] = []
    for step, batch in enumerate(batches, start=1):
        if step == clip_step:
            current_max_grad_norm = CONTROLLED_MAX_GRAD_NORM
        consumed_controls.append(current_max_grad_norm)
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model, batch).backward()
        if current_max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), current_max_grad_norm)
        optimizer.step()
    return [parameter.detach().clone() for parameter in model.parameters()], consumed_controls


def _run_foreign_grad_clip(
    family: str,
    tmp_path,
) -> tuple[list[torch.Tensor], list[float | None], object]:
    model, batches, loss_fn = _case(family)
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)
    native_config: dict[str, float | None] = {"max_grad_norm": None}

    class SetGradClipOnce(BaseAgent):
        name = "task-family-grad-clip-probe"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_max_grad_norm",
                    "verify a bound native control is consumed by the next task-family update",
                    {"max_grad_norm": CONTROLLED_MAX_GRAD_NORM},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_max_grad_norm(float(decision.payload["max_grad_norm"]))

    binding = NativeControlBinding(
        action="adjust_max_grad_norm",
        read=lambda: native_config["max_grad_norm"],
        write=lambda value: native_config.update(max_grad_norm=value),
        target="task-family-model.max_grad_norm",
    )
    experiment = (
        Experiment(f"task-family-grad-clip-{family}")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=STEPS)
        .interventions(
            InterventionPolicy(
                {
                    "adjust_max_grad_norm": InterventionRule(
                        max_calls=1,
                        cooldown_steps=0,
                        numeric_limits={
                            "max_grad_norm": NumericLimit(min_value=0.0, max_value=1.0)
                        },
                    )
                }
            )
        )
        .agent(SetGradClipOnce())
    )
    adapter = experiment.foreign_adapter(
        optimizer=optimizer,
        control_bindings={"adjust_max_grad_norm": binding},
    )

    consumed_controls: list[float | None] = []
    result = None
    for step, batch in enumerate(batches, start=1):
        consumed_controls.append(native_config["max_grad_norm"])
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        max_grad_norm = native_config["max_grad_norm"]
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        result = adapter.report_step(
            {"loss": float(loss.detach())},
            step=step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            save_checkpoint=False,
        )
        assert result.should_stop is (step == STEPS)

    final = adapter.finish()
    return [parameter.detach().clone() for parameter in model.parameters()], consumed_controls, final


@pytest.fixture(autouse=True)
def _single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("family", FAMILIES)
def test_foreign_control_matches_native_trajectory_across_task_families(family: str, tmp_path):
    native_baseline, native_baseline_lrs = _run_native(family, controlled=False)
    foreign_baseline, foreign_baseline_lrs, observed = _run_foreign(family, tmp_path / "baseline", controlled=False)

    assert foreign_baseline_lrs == native_baseline_lrs == [INITIAL_LR] * STEPS
    for native, foreign in zip(native_baseline, foreign_baseline, strict=True):
        torch.testing.assert_close(foreign, native, rtol=1e-6, atol=1e-7)
    assert observed.state.status == "max_steps_reached"
    assert observed.state.diagnostics.get("backend_contract_issues") is None

    native_controlled, native_controlled_lrs = _run_native(family, controlled=True)
    foreign_controlled, foreign_controlled_lrs, controlled = _run_foreign(
        family, tmp_path / "controlled", controlled=True
    )
    assert native_controlled_lrs == foreign_controlled_lrs == [INITIAL_LR, CONTROLLED_LR, CONTROLLED_LR]
    for native, foreign in zip(native_controlled, foreign_controlled, strict=True):
        torch.testing.assert_close(foreign, native, rtol=1e-6, atol=1e-7)
    assert any(not torch.equal(base, changed) for base, changed in zip(native_baseline, native_controlled, strict=True))
    assert controlled.state.diagnostics["intervention_counts"]["adjust_learning_rate"] == 1


def test_foreign_control_matches_native_gan_with_two_optimizers(tmp_path):
    initial_lrs = (INITIAL_LR, INITIAL_LR / 2)
    controlled_lrs = (CONTROLLED_LR, CONTROLLED_LR / 2)
    batches_generator = torch.Generator().manual_seed(731)
    real_batches = [torch.randn(5, 2, generator=batches_generator) for _ in range(STEPS)]
    noise_batches = [torch.randn(5, 3, generator=batches_generator) for _ in range(STEPS)]

    def run(mode: str):
        class _ScaleBothOptimizers(BaseAgent):
            name = "gan-multiple-optimizer-lr-agent"

            def decide(self, graph, state):
                if state.step == 1:
                    return AgentDecision(
                        "adjust_learning_rate",
                        "scale generator and discriminator optimizer groups together",
                        {"learning_rate": controlled_lrs[0]},
                    )
                return None

            def apply(self, graph, mutations, decision):
                mutations.set_learning_rate(decision.payload["learning_rate"])

        torch.manual_seed(730)
        generator = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2))
        discriminator = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
        optimizers = (
            torch.optim.SGD(generator.parameters(), lr=initial_lrs[0], momentum=0.8),
            torch.optim.SGD(discriminator.parameters(), lr=initial_lrs[1], momentum=0.8),
        )
        adapter = None
        if mode in {"observe", "agent"}:
            experiment = (
                Experiment(f"foreign-gan-{mode}")
                .artifacts(tmp_path / mode)
                .optimizer("sgd", learning_rate=initial_lrs[0])
                .goal(primary_metric="loss", direction="min", max_steps=STEPS)
            )
            if mode == "agent":
                experiment.interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=1,
                        cooldown_steps=0,
                        min_lr=1e-5,
                        max_lr=0.2,
                    )
                ).agent(_ScaleBothOptimizers())
            adapter = experiment.foreign_adapter(optimizer=optimizers)

        used_lrs: list[tuple[float, float]] = []
        losses: list[float] = []
        for step, (real, noise) in enumerate(zip(real_batches, noise_batches, strict=True), start=1):
            if mode == "native_controlled" and step == 2:
                for optimizer, target_lr in zip(optimizers, controlled_lrs, strict=True):
                    for group in optimizer.param_groups:
                        group["lr"] = target_lr
            used_lrs.append(tuple(float(optimizer.param_groups[0]["lr"]) for optimizer in optimizers))

            generator_optimizer, discriminator_optimizer = optimizers
            discriminator_optimizer.zero_grad(set_to_none=True)
            fake = generator(noise).detach()
            real_loss = nn.functional.binary_cross_entropy_with_logits(
                discriminator(real), torch.ones(5, 1)
            )
            fake_loss = nn.functional.binary_cross_entropy_with_logits(
                discriminator(fake), torch.zeros(5, 1)
            )
            discriminator_loss = real_loss + fake_loss
            discriminator_loss.backward()
            discriminator_optimizer.step()

            generator_optimizer.zero_grad(set_to_none=True)
            generated = generator(noise)
            generator_loss = nn.functional.binary_cross_entropy_with_logits(
                discriminator(generated), torch.ones(5, 1)
            )
            generator_loss.backward()
            generator_optimizer.step()

            loss = discriminator_loss + generator_loss
            losses.append(float(loss.detach()))
            if adapter is not None:
                result = adapter.report_step(
                    {"loss": losses[-1]},
                    step=step,
                    learning_rate=float(generator_optimizer.param_groups[0]["lr"]),
                    run_agents=mode == "agent",
                    save_checkpoint=False,
                )
                assert result.should_stop is (step == STEPS)

        summary = {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
            "losses": losses,
            "used_lrs": used_lrs,
        }
        final = adapter.finish() if adapter is not None else None
        return summary, final, adapter

    def assert_tree_close(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                assert_tree_close(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            assert type(left) is type(right)
            assert len(left) == len(right)
            for left_item, right_item in zip(left, right, strict=True):
                assert_tree_close(left_item, right_item)
        elif isinstance(left, float):
            assert left == pytest.approx(right, rel=1e-6, abs=1e-7)
        else:
            assert left == right

    baseline, _, _ = run("baseline")
    observed, observe_result, observe_adapter = run("observe")
    controlled, controlled_result, controlled_adapter = run("agent")
    native, _, _ = run("native_controlled")

    assert baseline["used_lrs"] == observed["used_lrs"] == [initial_lrs] * STEPS
    assert controlled["used_lrs"] == native["used_lrs"] == [initial_lrs, *([controlled_lrs] * (STEPS - 1))]
    assert_tree_close(baseline, observed)
    assert_tree_close(native, controlled)
    assert any(
        not torch.equal(baseline[part][key], controlled[part][key])
        for part in ("generator", "discriminator")
        for key in baseline[part]
    )
    assert observe_result.state.step == controlled_result.state.step == STEPS
    assert observe_adapter.capabilities().for_action("adjust_learning_rate").target == "optimizers.param_groups"
    assert controlled_result.state.diagnostics["intervention_counts"]["adjust_learning_rate"] == 1


def test_causal_language_model_trains_and_generates_without_future_token_leakage():
    model, batches, loss_fn = _case("generation")
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model, batch).backward()
        optimizer.step()

    model.eval()
    prefix = batches[0][0][:1, :5]
    changed_future = prefix.clone()
    changed_future[:, 3:] = (changed_future[:, 3:] + 1) % 17
    prefix_logits = model(prefix)
    changed_logits = model(changed_future)
    torch.testing.assert_close(prefix_logits[:, :3], changed_logits[:, :3], rtol=1e-6, atol=1e-7)

    generated = model.generate(prefix, max_new_tokens=3)
    assert generated.shape == (1, prefix.shape[1] + 3)
    assert int(generated.min()) >= 0 and int(generated.max()) < 17


@pytest.mark.parametrize("family", FAMILIES)
def test_foreign_scalar_binding_matches_native_gradient_clipping_across_task_families(family: str, tmp_path):
    native_baseline, baseline_controls = _run_native_grad_clip(family, clip_step=None)
    native_reference, reference_controls = _run_native_grad_clip(family, clip_step=2)
    foreign_controlled, foreign_controls, result = _run_foreign_grad_clip(family, tmp_path)

    assert baseline_controls == [None] * STEPS
    assert reference_controls == foreign_controls == [None, CONTROLLED_MAX_GRAD_NORM, CONTROLLED_MAX_GRAD_NORM]
    for reference, foreign in zip(native_reference, foreign_controlled, strict=True):
        torch.testing.assert_close(foreign, reference, rtol=1e-6, atol=1e-7)
    assert any(
        not torch.equal(base, controlled)
        for base, controlled in zip(native_baseline, native_reference, strict=True)
    )
    assert result.state.diagnostics["intervention_counts"]["adjust_max_grad_norm"] == 1
