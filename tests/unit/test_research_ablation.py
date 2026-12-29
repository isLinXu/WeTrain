from dataclasses import replace

import pytest

from wetrain import AblationPrediction, AblationStudy, ResearchQuestion, ResearchRunResult, render_ablation_markdown


def study(**kwargs):
    fields = dict(
        question=ResearchQuestion("Which changes improve loss?", direction="min"),
        baseline={"rate": 1, "clip": False, "epochs": 5},
        factors={"rate": [2], "clip": [True]},
        conditions={"small": {"width": 4}, "large": {"width": 8}},
        seeds=[1, 2, 3],
        minimum_effect=0.5,
        predictions={
            "general": AblationPrediction("If extra rate always helps", "rate", 2, "benefit"),
            "local": AblationPrediction("If the small model benefits", "rate", 2, "benefit", {"width": 4}),
        },
    )
    return AblationStudy(**{**fields, **kwargs})


def runner(p):
    v = p.variant
    shift = 0 if v["rate"] == 1 else (-2 if v["width"] == 4 else 1)
    return {"loss": 10 + v["seed"] + shift}


def test_matched_design_reuses_controls_and_tests_predictions():
    spec = study(max_runs=18)
    plan = spec.plan()
    assert len(plan["runs"]) == 18 and len(plan["comparisons"]) == 4
    for c in plan["comparisons"]:
        for a, b in zip(c["control"], c["treatment"], strict=True):
            av, bv = plan["runs"][a], plan["runs"][b]
            assert {k for k in av if av[k] != bv[k]} == {c["factor"]}
    report = spec.run(runner)
    assert report["plan"] == plan
    assert [f["outcome"] for f in report["findings"].values()] == ["benefit", "negligible", "harm", "negligible"]
    assert report["deductions"]["general"] == {
        "outcome": "counterexample",
        "evidence": {"contrast-0": "consistent", "contrast-2": "counterexample"},
    }
    assert report["deductions"]["local"]["outcome"] == "consistent"
    rows = [ResearchRunResult(**r) for r in reversed(report["runs"])]
    assert spec.analyze(rows)["findings"] == report["findings"]
    for bad in ([*rows, rows[0]], [replace(rows[0], variant={})], [replace(rows[0], proposal_id="unknown")]):
        with pytest.raises(ValueError):
            spec.analyze(bad)
    md = render_ablation_markdown(report)
    assert "small" in md and "large" in md and "有实际退步" in md and "出现反例" in md


@pytest.mark.parametrize(
    "updates",
    [
        {"max_runs": 17},
        {"seeds": [True, 2]},
        {"seeds": [1, 1]},
        {"minimum_effect": float("inf")},
        {"conditions": {"bad": {"rate": 1}}},
        {"conditions": {"a": {}, "b": {}}},
        {"factors": {"other": [1]}},
        {"factors": {"rate": [1]}},
        {"factors": {"rate": []}},
        {"predictions": {"never": AblationPrediction("x", "rate", 2, "harm", {"width": 10})}},
    ],
)
def test_invalid_design_never_starts_training(updates):
    with pytest.raises(ValueError):
        study(**updates).run(lambda p: pytest.fail("should not execute"))


def test_failed_pairs_appear_and_do_not_support_a_prediction():
    def flaky(p):
        if p.variant["rate"] == 2 and p.variant["seed"] == 3:
            raise RuntimeError("failed GPU")
        return runner(p)

    report = study().run(flaky)
    f = report["findings"]["contrast-0"]
    assert f["outcome"] == "incomplete" and len(f["pairs"]) == 2 and f["interval"] is None
    assert f["exclusions"][0]["seed"] == 3
    assert "failed GPU" in str(report["runs"])
    assert report["deductions"]["general"]["outcome"] == "unresolved"


def test_direction_metric_field_and_single_observation():
    q = ResearchQuestion("Which improves quality?", direction="max", selection_metric="metadata.quality")
    r = study(question=q, seeds=[1]).run(lambda p: {"metric": 50, "metadata": {"quality": p.variant["rate"]}})
    assert r["findings"]["contrast-0"]["mean_gain"] == 1
    assert r["findings"]["contrast-0"]["outcome"] == "uncertain"
    assert r["deductions"]["local"]["outcome"] == "unresolved"


def test_positive_gap_below_minimum_and_absent_result():
    spec = study(minimum_effect=3)
    r = spec.run(runner)
    assert r["findings"]["contrast-0"]["outcome"] == "negligible"
    assert r["deductions"]["local"]["outcome"] == "counterexample"
    incomplete = spec.analyze([])
    assert incomplete["findings"]["contrast-0"]["mean_gain"] is None
    assert len(incomplete["induction"]["incomplete"]) == 4


def test_cli_plan_run_and_reanalyze(tmp_path, capsys):
    import json
    from dataclasses import asdict

    from wetrain.cli import main

    req = tmp_path / "request.json"
    req.write_text(json.dumps(asdict(study())))
    base = ["research", "ablate", "--request", str(req)]
    assert main(base) == 0
    assert len(json.loads(capsys.readouterr().out)["runs"]) == 18
    runner_file = tmp_path / "trainer.py"
    runner_file.write_text("def train(p):\n    print('training')\n    return {'metric':p.variant['rate']}\n")
    assert main([*base, "--runner", f"{runner_file}:train"]) == 0
    output = capsys.readouterr()
    assert "training" in output.err
    report = json.loads(output.out)
    saved = tmp_path / "evidence.json"
    saved.write_text(json.dumps(report))
    assert main([*base, "--results", str(saved), "--markdown"]) == 0
    assert "从前提推导的预测及检验" in capsys.readouterr().out
    saved.write_text("[]")
    assert main([*base, "--results", str(saved)]) == 2
    req.write_text(json.dumps(asdict(study(minimum_effect=5))))
    saved.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="design differs"):
        main([*base, "--results", str(saved)])
