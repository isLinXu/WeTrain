"""Exercise native optimizer writes, not just decisions returned by the gate."""

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from examples import protect_pytorch

import wetrain

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize("rollback", [False, True])
def test_pytorch_comparison(rollback):
    result = protect_pytorch.run_rollback() if rollback else protect_pytorch.run()
    for arm in ("clean", "baseline", "protected"):
        run = result[arm]
        assert run["global_step"] == 5
        assert run["finite_weights"] is (arm != "baseline")
        assert run["finite_optimizer"] is (arm != "baseline")
        assert run["optimizer_steps"] == (4 if arm == "protected" else 5)
    guard = result["guard"]
    assert (guard["attempts"], guard["committed"], guard["skipped"], guard["restored"]) == (
        5,
        4,
        int(not rollback),
        int(rollback),
    )
    assert guard["history"][1]["status"] == ("restored" if rollback else "skipped")
    assert [e["lr_scale"] for e in guard["history"][2:]] == [0.5, 0.75, 1.0]


def pair():
    p, q = (torch.nn.Parameter(torch.ones(())) for _ in range(2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 0.1}, {"params": [q], "lr": 0.01}])
    return p, q, opt


def step(p, q, opt, x, y):
    p.grad, q.grad = torch.full_like(p, x), torch.full_like(q, y)
    opt.step()


@pytest.mark.parametrize("x", [float("inf"), -float("inf"), float("nan"), 3.01])
def test_entire_update_vetoed_including_decay_counters_and_both_moments(x):
    p, q, opt = pair()
    with wetrain.protect(opt, max_grad_norm=5) as guard:
        step(p, q, opt, 3, 4)
        assert guard.last_committed
        before = deepcopy((p, q, opt.state_dict()))
        step(p, q, opt, x, 4)
        torch.testing.assert_close((p, q, opt.state_dict()), before, rtol=0, atol=0)
        assert not guard.last_committed and guard.skipped == 1
        assert p.grad is None and q.grad is None
        step(p, q, opt, 3, 4)
        assert guard.last_committed and guard.history[-1]["lr_scale"] == 1


@pytest.mark.parametrize("kind", ["weight", "moment", "error"])
def test_rollback_is_exact_and_propagates_errors(kind):
    p, q, opt = pair()

    def corrupt(optimizer, args, kwargs):
        with torch.no_grad():
            if kind == "moment":
                optimizer.state[q]["exp_avg_sq"].fill_(float("inf"))
            else:
                p.fill_(float("nan"))
            if kind == "error":
                raise ArithmeticError("failed after writing")

    with wetrain.protect(opt, rollback=True, lr_factor=0.5) as guard:
        step(p, q, opt, 1, 2)
        step(p, q, opt, float("nan"), 1)
        before = deepcopy((p, q, opt.state_dict()))
        with opt.register_step_post_hook(corrupt):
            if kind == "error":
                with pytest.raises(ArithmeticError, match="after writing"):
                    step(p, q, opt, 1, 2)
            else:
                step(p, q, opt, 1, 2)
        assert guard.restored == 1 and not guard.last_committed
        assert p.grad is None and q.grad is None
        torch.testing.assert_close((p, q, opt.state_dict()), before, rtol=0, atol=0)
        step(p, q, opt, 1, 2)
        assert guard.committed == 2 and guard.history[-1]["lr_scale"] == 0.5


def test_refuse_corrupt_anchor_and_restore_empty_state():
    p, q, opt = pair()
    with wetrain.protect(opt, rollback=True) as guard:
        with opt.register_step_post_hook(lambda *_: opt.state[p]["exp_avg"].fill_(float("inf"))):
            step(p, q, opt, 1, 2)
        assert not opt.state and guard.restored == 1
        assert p.item() == q.item() == 1
        step(p, q, opt, 1, 2)
        opt.state[p]["exp_avg"].fill_(float("inf"))
        with pytest.raises(FloatingPointError, match="clean checkpoint"):
            step(p, q, opt, 1, 2)
        assert opt.state[p]["step"].item() == 1
        assert not guard.last_committed


@pytest.mark.parametrize("scheduler_first", [False, True])
def test_recovery_follows_live_schedule_and_detaches(scheduler_first):
    p, q, opt = pair()
    if scheduler_first:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.5)
    with wetrain.protect(opt, lr_factor=0.5) as guard:
        if not scheduler_first:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.5)
        seen = []

        def observe(optimizer, *args):
            seen.append([group["lr"] for group in optimizer.param_groups])

        with opt.register_step_post_hook(observe):
            for value in [float("nan"), 1, 1, 1]:
                step(p, q, opt, value, 1)
                if guard.last_committed:
                    scheduler.step()
        for rates, multiplier in zip(seen, [0.5, 0.375, 0.25], strict=True):
            assert rates == pytest.approx([0.1 * multiplier, 0.01 * multiplier])
        assert scheduler.get_last_lr() == pytest.approx([0.0125, 0.00125])
    guard.detach()
    step(p, q, opt, 1, 1)
    assert guard.attempts == 4 and opt.state[p]["step"].item() == 4


def test_repeated_fault_resets_window_and_absent_grad_does_not_consume_it():
    p, q, opt = pair()
    rate = torch.tensor(0.1)
    opt.param_groups[0]["lr"] = rate
    opt.param_groups[1]["lr"] = 0
    with wetrain.protect(opt, max_grad_norm=2, lr_factor=0.25, recovery_steps=2) as guard:
        step(p, q, opt, 5, 0)
        opt.step()  # no gradients after a veto
        for value in (1, 5, 1, 1, 1):
            step(p, q, opt, value, 0)
            assert opt.param_groups[0]["lr"] is rate and rate.item() == pytest.approx(0.1)
            assert opt.param_groups[1]["lr"] == 0
        assert [row["lr_scale"] for row in guard.history if row["status"] == "committed"] == [0.25, 0.25, 0.625, 1]
        assert q.item() == 1


def test_policy_denial_does_not_partially_change_groups():
    p, q, opt = pair()
    policy = wetrain.InterventionPolicy.learning_rate(min_lr=0.006)
    with wetrain.protect(opt, lr_factor=0.5, policy=policy) as guard:
        step(p, q, opt, float("inf"), 1)
        step(p, q, opt, 1, 1)
        assert guard.history[-1]["lr_scale"] == 1
        assert "minimum" in guard.history[-1]["lr_reason"]
        step(p, q, opt, 1, 1)
        assert guard.history[-1]["lr_scale"] == 0.75


def test_pre_hooks_and_closures_run_once_and_other_observers_survive():
    p = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.SGD([p], lr=0.1)
    original = opt.step
    calls = []

    def closure():
        calls.append(1)
        opt.zero_grad()
        loss = p.square()
        loss.backward()
        return loss

    def corrupt(*args):
        p.grad.fill_(float("nan"))

    with wetrain.attach(opt) as monitor:
        with wetrain.protect(opt, max_grad_norm=1) as guard:
            with pytest.raises(ValueError, match="protected"):
                wetrain.protect(opt)
            assert opt.step(closure).item() == 1
            assert opt.step(closure=closure).item() == 1
            assert len(calls) == 2 and p.item() == 1
            with opt.register_step_pre_hook(corrupt):
                p.grad = torch.zeros_like(p)
                opt.step()
            assert guard.skipped == 3 and monitor.steps == 0
        assert opt.step == original
        assert not opt._optimizer_step_pre_hooks
        opt.step(closure)
        assert monitor.steps == 1 and p.item() == pytest.approx(0.8)


def test_sparse_gradients_and_large_finite_half_norm():
    weight = torch.nn.Parameter(torch.zeros(2))
    sgd = torch.optim.SGD([weight], lr=0.1)
    with wetrain.protect(sgd, max_grad_norm=3) as guard:
        weight.grad = torch.sparse_coo_tensor([[0, 0]], [2.0, 2.0], (2,))
        sgd.step()
        assert guard.skipped == 1 and guard.history[-1]["grad_norm"] == 4
    half = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16))
    opt = torch.optim.SGD([half], lr=0.001)
    with wetrain.protect(opt) as guard:
        half.grad = torch.full_like(half, 60000)
        opt.step()
        assert guard.committed == 1 and guard.history[-1]["grad_norm"] > 65000


@pytest.mark.parametrize(
    "options",
    [
        {"max_grad_norm": -1},
        {"max_grad_norm": float("nan")},
        {"max_grad_norm": float("inf")},
        {"lr_factor": 0},
        {"lr_factor": 1.01},
        {"lr_factor": float("nan")},
        {"recovery_steps": True},
        {"recovery_steps": 0},
        {"recovery_steps": 1.5},
        {"rollback": 1},
    ],
)
def test_bad_config(options):
    with pytest.raises((ValueError, TypeError)):
        wetrain.protect(pair()[2], **options)


def test_refuse_multi_evaluation_optimizers_and_rank_local_vetoes(monkeypatch):
    p, q, opt = pair()
    with pytest.raises(TypeError, match="SGD"):
        wetrain.protect(torch.optim.LBFGS([p]))
    with wetrain.protect(opt):
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
        with pytest.raises(RuntimeError, match="consensus"):
            step(p, q, opt, 1, 1)
        assert not opt.state


def test_bounded_independent_history():
    p, q, opt = pair()
    with wetrain.protect(opt) as guard:
        for _ in range(101):
            step(p, q, opt, 1, 1)
    history = guard.summary()["history"]
    assert len(history) == 100
    history[0]["step"] = -1
    assert guard.history[0]["step"] == 2


def test_cached_step_cannot_bypass_protection():
    p, q, opt = pair()
    cached = opt.step
    with wetrain.protect(opt):
        p.grad = torch.full_like(p, float("nan"))
        with pytest.raises(RuntimeError, match="cached"):
            cached()
        assert not opt.state and p.item() == 1
    p.grad = torch.ones_like(p)
    cached()
    assert opt.state[p]["step"].item() == 1


def test_preserve_lr_assignments_made_by_native_post_hooks():
    p, q, opt = pair()
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.5)
    with opt.register_step_post_hook(lambda *_: scheduler.step()), wetrain.protect(opt, lr_factor=0.5) as guard:
        step(p, q, opt, float("nan"), 1)
        step(p, q, opt, 1, 1)
        assert guard.history[-1]["learning_rate"] == pytest.approx(0.05)
        assert scheduler.get_last_lr() == pytest.approx([0.025, 0.0025])
        assert [g["lr"] for g in opt.param_groups] == scheduler.get_last_lr()


def test_small_factor_survives_rounding():
    p, q, opt = pair()
    with wetrain.protect(opt, lr_factor=1e-20) as guard:
        step(p, q, opt, float("inf"), 1)
        step(p, q, opt, 1, 1)
        assert guard.history[-1]["lr_scale"] == 1e-20


def test_rollback_supports_sparse_sgd_momentum():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
    with wetrain.protect(opt, rollback=True) as guard:
        for _ in range(2):
            p.grad = torch.sparse_coo_tensor([[0]], [1.0], (2,))
            opt.step()
        assert guard.committed == 2
        assert opt.state[p]["momentum_buffer"].is_sparse
        before = opt.state[p]["momentum_buffer"].clone()

        def corrupt(*args):
            opt.state[p]["momentum_buffer"]._values().fill_(float("inf"))

        with opt.register_step_post_hook(corrupt):
            opt.step()
        assert guard.restored == 1 and p[0].item() == pytest.approx(-0.29)
        torch.testing.assert_close(before, opt.state[p]["momentum_buffer"])


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_clean_optimizer_and_state_match_unguarded_native(name):
    optimizer = getattr(torch.optim, name)
    left, right = (torch.nn.Parameter(torch.tensor([0.5, -0.25])) for _ in range(2))
    native, protected = (optimizer([p], lr=0.1, weight_decay=0.01) for p in (left, right))
    with wetrain.protect(protected, lr_factor=0.5, rollback=True) as guard:
        for _ in range(5):
            for p, opt in [(left, native), (right, protected)]:
                opt.zero_grad()
                (p - 2).square().sum().backward()
                opt.step()
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            torch.testing.assert_close(native.state_dict(), protected.state_dict(), rtol=0, atol=0)
        assert guard.committed == guard.attempts == 5


def test_intervention_budget_is_per_write_not_per_group():
    p, q, opt = pair()
    policy = wetrain.InterventionPolicy.learning_rate(max_calls=1)
    with wetrain.protect(opt, lr_factor=0.5, policy=policy) as guard:
        for x in (float("nan"), 1, 1):
            step(p, q, opt, x, 1)
        assert [event["lr_scale"] for event in guard.history] == [1, 0.5, 1]
        assert "budget exhausted" in guard.history[-1]["lr_reason"]
