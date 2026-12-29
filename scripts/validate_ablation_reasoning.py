"""Run an explicit research request through the paired ablation SDK on UCI drift."""

import argparse
import hashlib
import json
import math
import tempfile
from functools import partial
from pathlib import Path
from statistics import mean

from wetrain import AblationStudy, render_ablation_markdown


def save(path, payload, *, lock=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "result.json"
        pending.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        if lock:
            try:
                path.hardlink_to(pending)
            except FileExistsError:
                if json.loads(path.read_bytes()) != payload:
                    raise ValueError(
                        f"Different design already locked in {path.parent}; use another output directory"
                    ) from None
        else:
            pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "run"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    study = AblationStudy.from_dict(request)
    plan = study.plan()
    if study.question.primary_metric != "accuracy_pp" or study.question.selection_metric != "metric":
        raise ValueError("The gas runner reports accuracy_pp")
    for v in plan["runs"].values():
        if (
            (set(v) - {"rates"}) != {"model", "lr", "seed", "arm", "epochs"}
            or v["model"] not in {"linear", "mlp", "deep"}
            or v["arm"] not in {"online", "fixed", "frozen"}
            or (v["arm"] == "frozen" and (len(v.get("rates", [])) != v["epochs"] or v["rates"][0] != v["lr"]))
            or v["epochs"] < 1
            or v["lr"] <= 0
        ):
            raise ValueError(f"Unsupported gas experiment configuration: {v}")
    lock = args.out / "ablation_reasoning_design.json"
    if args.phase == "plan":
        save(lock, plan, lock=True)
        return
    if not args.data or plan != json.loads(lock.read_bytes()):
        raise ValueError("Specify the dataset and use the request matching the saved design")
    import torch
    from validate_gas_drift import data, model
    from validate_policy_transfer import DivergedTrial, train

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts, panels, split = data(args.data, True)
    future = {p: panels[p] for p in ("7", "8", "9", "10")}
    with tempfile.TemporaryDirectory() as tmp:

        def runner(proposal):
            settings = dict(proposal.variant)
            make_model = partial(model, settings.pop("model"))
            try:
                r = train(
                    "gas-ablation", parts, Path(tmp), model_factory=make_model, evaluation_panels=future, **settings
                )
            except DivergedTrial as exc:
                return dict(status="failed", metric=None, metadata=exc.record)
            metric = 100 * mean(s["accuracy"] for s in r["panels"].values())
            if not all(math.isfinite(s["ce"]) for s in r["panels"].values()):
                raise ValueError("Non-finite evaluation loss")
            return dict(
                metric=metric,
                metadata=dict(
                    updates=r["updates"],
                    digest=r["digest"],
                    rates=r["epoch_first_lr"],
                    interventions=r["interventions"],
                    panels=r["panels"],
                    monitor_ce=r["validation"][-1]["ce"],
                ),
            )

        result = study.run(runner)
    result["provenance"] = dict(
        design_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
        archive_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        split=split,
    )
    save(args.out / "ablation_reasoning_results.json", result)
    (args.out / "ablation_report.md").write_text(render_ablation_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
