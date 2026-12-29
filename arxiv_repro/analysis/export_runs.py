"""Export allow-listed observations, omitting texts, credentials, paths and local identifiers."""

import json
import sys
from pathlib import Path


def select(obj, names):
    return {key: obj[key] for key in names.split()}


def export(root):
    for file in sorted((root / "agent_outer_loop").glob("*_s[012].json")):
        raw = json.loads(file.read_text())
        record = select(raw, "scenario arm seed steps acc_n final_accuracy final_heldout_nll")
        record["decisions"] = []
        for d in raw["decisions"]:
            decision = select(d, "step lr_before lr_after")
            decision["applied"] = d["applied"].split(":")[0].split("(")[0]
            if decision["applied"].startswith("set_lr"):
                decision["applied"] = "set_lr"
            assert decision["applied"] in ("hold", "set_lr", "rollback"), decision["applied"]
            decision["action"] = {k: d["action"][k] for k in ("clamped_from",) if k in d["action"]}
            decision["llm_calls"] = [
                {"mcp_verdict": {"approved": c["mcp_verdict"]["approved"]}}
                for c in d.get("llm_calls", [])
                if c.get("mcp_verdict")
            ]
            if d.get("mcp_verdict"):
                decision["mcp_verdict"] = select(d["mcp_verdict"], "approved")
            record["decisions"].append(decision)
        yield file.relative_to(root).as_posix(), record
    for file in sorted((root / "trl_nccl").glob("*_s4[234]/train_summary.json")):
        raw = json.loads(file.read_text())
        keys = (
            "mode arm fault seed steps world_size vetoed_steps fault_steps split_decision_steps "
            "max_cross_rank_param_divergence metric_ms_mean barrier_ms_mean train_reward_curve sec_per_step"
        )
        yield file.relative_to(root).as_posix(), select(raw, keys)
        ev = file.with_name("eval.json")
        yield ev.relative_to(root).as_posix(), select(json.loads(ev.read_text()), "per_problem eval_n accuracy")
    ev = root / "trl_nccl/base_eval.json"
    yield ev.relative_to(root).as_posix(), select(json.loads(ev.read_text()), "per_problem eval_n accuracy")


if __name__ == "__main__":
    print(json.dumps(dict(export(Path(sys.argv[1]))), allow_nan=False, separators=(",", ":")))
