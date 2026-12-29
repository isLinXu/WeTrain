"""Cross-check completed runs and the paired comparison in the veRL supplement."""

from statistics import mean, stdev

import pytest

from scripts.summarize_verl_runs import groups


def test_completed_runs_and_rejections():
    data = groups()
    assert sum(map(len, data.values())) == 53
    for study, arm, steps in [("verl_rlvr_ab", "wetrain_curr", 12), ("verl_7b_stress", "curr_rel_trust_region", 8)]:
        row = data[study, "nan", arm][42]
        assert int(row["n_vetoes"]) == 1
        assert int(row["steps"]) == steps
    pool = data["verl_rlvr_p192_kl010", "none", "wetrain_curr"]
    assert sum(int(row["n_vetoes"]) for row in pool.values()) == 39
    assert sum(int(row["steps"]) for row in pool.values()) == 72


def test_paired_anchor_contrast():
    data = groups()
    veto = data["verl_kl_methods_05b", "none", "curr_hard_veto"]
    anchor = data["verl_kl_methods_05b", "none", "curr_anchor_rollback"]
    assert anchor.keys() == veto.keys() == {42, 43, 44}
    diff = [100 * (float(anchor[s]["final_acc"]) - float(veto[s]["final_acc"])) for s in veto]
    assert mean(diff) == pytest.approx(7.0)
    assert stdev(diff) == pytest.approx(1.80, abs=0.005)
    assert sum(int(row["n_vetoes"]) for row in veto.values()) == 25
