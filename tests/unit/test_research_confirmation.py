import pytest

from wetrain import confirm_candidate, confirm_candidate_across_panels


def check(values, **kwargs):
    return confirm_candidate(
        candidate="agent",
        baseline="native",
        seeds=list(range(len(values))),
        evaluate=lambda name, seed: values[seed] if name == "agent" else 0.0,
        **kwargs,
    )


@pytest.mark.parametrize(("direction", "sign"), [("min", -1), ("max", 1)])
def test_requires_both_pair_wins_and_effect_size(direction, sign):
    result = check([sign, sign, sign * -0.5], direction=direction, min_improvement=0.5)
    assert result["selected"] == "agent"
    assert result["wins"] == 2 and result["mean_gain"] == 0.5
    assert [r["gain"] for r in result["pairs"]] == [1, 1, -0.5]
    for gains in ([3, 0, 0], [1, 1, -2], [0.1, 0.1, 0.1]):
        report = check([v * sign for v in gains], direction=direction, min_improvement=0.5)
        assert report["selected"] == "native"


def test_same_policy_avoids_duplicate_trials():
    result = confirm_candidate(
        candidate="x",
        baseline="x",
        direction="min",
        seeds=[1, 2],
        evaluate=lambda *_: pytest.fail("unexpected training"),
    )
    assert result["selected"] == "x" and result["reason"] == "same_candidate"
    assert result["pairs"] == [] and result["mean_gain"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"seeds": []},
        {"seeds": [1, 1]},
        {"seeds": [True]},
        {"min_wins": 3},
        {"min_improvement": -1},
        {"direction": "other"},
        {"evaluate": lambda *_: float("nan")},
        {"evaluate": lambda name, seed: None if name == "agent" else 0.0},
    ],
)
def test_invalid_confirmation_fails(changes):
    args = dict(candidate="agent", baseline="native", direction="max", seeds=[1, 2], evaluate=lambda *_: 0.0)
    with pytest.raises(ValueError):
        confirm_candidate(**{**args, **changes})


def test_each_panel_must_pass_including_metric_direction_and_threshold():
    def check(last):
        def score(policy, seed, panel):
            if policy == "old":
                return 10.0
            return 2.0 if panel == "large" else last[seed]

        return confirm_candidate_across_panels(
            candidate="new",
            baseline="old",
            panels=["large", "small"],
            seeds=[0, 1, 2],
            direction="min",
            min_improvement=0.5,
            evaluate=score,
        )

    rejected = check([9.9, 9.9, 9.9])
    assert rejected["selected"] == "old"
    assert rejected["panels"]["large"]["selected"] == "new"
    assert rejected["panels"]["small"]["wins"] == 3
    assert check([9.0, 8.0, 10.1])["selected"] == "new"


@pytest.mark.parametrize("panels", [[], "ab", ["a", "a"], ["a", " "], [None]])
def test_invalid_confirmation_panels(panels):
    with pytest.raises(ValueError):
        confirm_candidate_across_panels(
            candidate="x",
            baseline="x",
            seeds=[1],
            panels=panels,
            direction="max",
            evaluate=lambda *_: pytest.fail("unexpected scoring"),
        )


def test_same_candidate_skips_every_panel_and_invalid_scores_propagate():
    kwargs = dict(baseline="x", seeds=[1], panels=["a", "b"], direction="max")
    report = confirm_candidate_across_panels(
        candidate="x", evaluate=lambda *_: pytest.fail("unexpected score"), **kwargs
    )
    assert report["reason"] == "same_candidate" and list(report["panels"]) == ["a", "b"]
    with pytest.raises(ValueError, match="Invalid confirmation metric"):
        confirm_candidate_across_panels(
            candidate="new", evaluate=lambda _, __, p: 1 if p == "a" else float("nan"), **kwargs
        )
