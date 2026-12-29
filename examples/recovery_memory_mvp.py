from __future__ import annotations

from pathlib import Path

from wetrain import Experiment, HumanSupervisor, InterventionPolicy, MemoryAgent, RecoveryAgent, ReportAgent


def make_flaky_training_step():
    failure_injected = False

    def flaky_training_step(ctx):
        nonlocal failure_injected
        model = ctx.graph.get("counter_model").config
        model["value"] += 1

        if ctx.state.step == 3 and not failure_injected:
            failure_injected = True
            raise RuntimeError("simulated runtime fault")

        loss = max(0.0, 10.0 - model["value"])
        return {
            "metrics": {"loss": loss},
            "diagnostics": {"value": model["value"]},
        }

    return flaky_training_step


def main() -> None:
    exp = (
        Experiment("recovery-memory-mvp")
        .artifacts(Path("artifacts"))
        .model("counter_model", value=0)
        .optimizer("sgd", learning_rate=1.0)
        .goal(primary_metric="loss", direction="min", target=5.0, max_steps=8)
        .interventions(InterventionPolicy.restore_checkpoint(max_calls=2))
        .agent(MemoryAgent())
        .agent(RecoveryAgent())
        .agent(ReportAgent())
        .supervisor(HumanSupervisor(auto_approve={"persist_memory", "restore_checkpoint", "record_report"}))
        .runtime(make_flaky_training_step())
    )

    result = exp.run()
    print(result.report.summary if result.report else "no report")
    memory_path = Path("artifacts/recovery-memory-mvp/memory/records.jsonl")
    print(f"memory_records={len(memory_path.read_text(encoding='utf-8').splitlines())}")
    print("timeline:")
    for line in result.events.timeline()[-8:]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
