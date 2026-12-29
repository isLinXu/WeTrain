"""Tiny archive and queue checks. No remote clients or GPU dependencies."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from arxiv_repro import queues, reproduce


def test_queue_matrix(tmp_path):
    trl = dict(queues.trl_jobs(tmp_path, "local"))
    sft = dict(queues.sft_jobs(tmp_path, "local", False))
    clamp = dict(queues.sft_jobs(tmp_path, "local", True))
    assert (len(trl), len(sft), len(clamp)) == (17, 60, 12)
    assert not set(sft).intersection(clamp)
    assert "fsdp_bare_nan_s42" in trl
    for commands in trl.values():
        assert len(commands) == 2 and "--eval-only" in commands[1]
    cloud = dict(queues.cloud_jobs(tmp_path))
    assert len(cloud) == 3
    for (cmd,) in cloud.values():
        assert cmd[cmd.index("--eval-offset") + 1] == "320"
        assert cmd[cmd.index("--eval-k") + 1] == "2"
        assert cmd[cmd.index("--swanlab-mode") + 1] == "disabled"


def test_preview_does_not_create_jobs(tmp_path):
    for name in ("4b", "trl", "sft", "clamp"):
        subprocess.run([sys.executable, queues.__file__, name, "--output", tmp_path], check=True)
    assert not list(tmp_path.iterdir())


def test_tampered_input_fails(tmp_path, monkeypatch):
    reproduce.check_inputs()
    monkeypatch.setattr(reproduce, "BASE", tmp_path)
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  scores.csv\n")
    (tmp_path / "scores.csv").write_text("invalid")
    with pytest.raises(ValueError, match="Archive mismatch"):
        reproduce.check_inputs()


def test_reproduce_outside_repository(tmp_path):
    pytest.importorskip("numpy")
    reproduce.verify(tmp_path, False)
    assert len((tmp_path / "runs.csv").read_text().splitlines()) == 89
    assert len((tmp_path / "items.csv").read_text().splitlines()) == 2817
    paired = json.loads((tmp_path / "paired.json").read_text())
    assert paired["4B"]["contrasts"]["wetrain_no_surprisal-grpo"]["pp"] == pytest.approx(5.98958, abs=1e-5)


def test_report_adapter_evidence():
    """Count TRL once and keep the Gloo backend outside the adapter registry."""
    from wetrain.governance.certification import REGISTERED_ADAPTER_NAMES

    cases = json.loads((reproduce.ARCHIVE / "adapter_contracts.json").read_text())
    groups = [
        {"accelerate", "torchtune", "axolotl", "diffusers", "lerobot", "foreign"},
        {"megatron", "deepspeed", "torchtitan", "ray_train"},
        {"mlx_lm", "tunix"},
        {"pytrio", "twinkle", "verl", "openrlhf", "areal", "slime", "trl"},
    ]
    assert [len(g) for g in groups] == [6, 4, 2, 7]
    assert set.union(*groups) == set(cases) == set(REGISTERED_ADAPTER_NAMES)
    assert len(cases) == len(REGISTERED_ADAPTER_NAMES) == 19
    live = {"accelerate", "mlx_lm", "pytrio", "twinkle"}
    modalities = {"foreign", "diffusers", "lerobot"}
    paper = (reproduce.BASE / "paper/main.tex").read_text()
    table = paper.split(r"\label{tab:all19}")[1].split(r"\end{tabular}")[0]
    rows = [row for row in table.splitlines() if row.startswith(r"\code{")]
    targets = {row.split("}")[0][6:].replace(r"\_", "_") for row in rows}
    assert len(rows) == 12
    assert targets == cases.keys() - live - modalities
    for row in rows:
        fields = row.split(" & ")
        before, after = (float(x.strip("$%\\")) for x in fields[4].split(r" \to "))
        gain = float(fields[5].split("\\")[0].strip("$"))
        if "PPL" in fields[2]:
            # Each published input and gain is rounded to two decimals.
            low = 100 * (1 - (after + 0.005) / (before - 0.005))
            high = 100 * (1 - (after - 0.005) / (before + 0.005))
            assert low - 0.005 <= gain <= high + 0.005
        else:
            assert gain == pytest.approx(after - before, abs=0.01501)
