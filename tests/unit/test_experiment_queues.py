import subprocess
import sys

from scripts import experiment_queues as queues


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
