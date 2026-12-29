"""Replay a trainer's exported metrics without installing the training framework."""

import json
from pathlib import Path

import pytest

from wetrain.governance import FlightReplayer, PreCommitGatePolicy
from wetrain.governance.control_cli import main

SAMPLE = Path(__file__).resolve().parents[2] / "examples/replay_updates.csv"


def test_example_csv(tmp_path, capsys):
    out = tmp_path / "report.html"
    assert main(["replay", str(SAMPLE), "--max-grad-norm", "6", "--html-out", str(out), "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["assumed_commits"] is False
    assert report["original_first_reject_step"] == 5
    assert report["candidate_first_reject_step"] == 3
    assert report["candidate_reject_count"] == 2
    html = out.read_text(encoding="utf-8")
    assert "grad_norm_exceeded" in html and "<td>3</td><td>COMMIT" in html
    assert "Saved Compute" not in html


def test_sparse_csv_with_bom_and_extra_columns(tmp_path, capsys):
    path = tmp_path / "run.CSV"
    path.write_text("step,group,train/kl,grad_norm\n10,a,0.01,3\n20,a,0.2,3\n60,b,0.01,NaN\n", encoding="utf-8-sig")
    policy = PreCommitGatePolicy(max_kl=0.1, kl_metric="train/kl", max_grad_norm=4)
    report = FlightReplayer().replay(path, candidate_policy=policy)
    assert report.assumed_commits
    assert report.candidate_first_reject_step == 20
    assert report.candidate_reject_count == 2
    assert "non_finite" in report.step_outcomes[-1].candidate_reason
    assert report.estimated_saved_step_ratio == pytest.approx(1 / 3)
    assert "assumes all logged updates ran" in report.to_html()
    assert main(["replay", str(path), "--kl-metric", "train/kl"]) == 0
    output = capsys.readouterr().out
    assert "assumes all logged updates ran" in output and "0 -> 1" in output


@pytest.mark.parametrize("data, hint", [
    (None, "not a file"),
    ("step,kl\n", "No replay records"),
    ("step,loss\n0,1\n", "Missing CSV column"),
    ("step,kl,kl\n1,1,1\n", "duplicate"),
    ("step,kl\n1,0,0\n", "fields"),
    ("step,kl\n1,0\n1,1\n", "increasing"),
    ("step,kl\n1,\n", "numeric"),
    ("step,kl,committed\n1,2,skipped\n", "committed"),
])
def test_bad_csv_explains_failure(tmp_path, capsys, data, hint):
    path = tmp_path / "bad.csv"
    if data is not None:
        path.write_text(data, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["replay", str(path)])
    assert error.value.code == 2
    assert hint in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--max-grad-norm", "nan"], ["--max-kl", "inf"], ["--max-kl", "0"]])
def test_invalid_thresholds(args):
    with pytest.raises(SystemExit, match="2"):
        main(["replay", str(SAMPLE), *args])


def test_source_is_never_the_html_output(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("step,kl\n1,1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main(["replay", str(path), "--html-out", str(path)])
    assert path.read_text(encoding="utf-8") == "step,kl\n1,1\n"


def test_native_cli_diagnoses_metric_mismatch(tmp_path, capsys):
    log = tmp_path / "train.wtflight.jsonl"
    log.write_text('{"step": 1, "metrics": {"train/grad_norm": 7.5}}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main(["replay", str(log), "--max-grad-norm", "6"])
    assert "grad_norm" in capsys.readouterr().err
    assert main(["replay", str(log), "--grad-norm-metric", "train/grad_norm", "--max-grad-norm", "6"]) == 0
    assert "0 -> 1" in capsys.readouterr().out
