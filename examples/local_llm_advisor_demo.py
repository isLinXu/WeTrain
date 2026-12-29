from __future__ import annotations

import os

from wetrain import Experiment, LLMAdvisorAgent, OllamaConfig, OllamaNativeLLMClient


def training_step(ctx):
    lr = ctx.graph.get("optimizer").config["learning_rate"]
    value = ctx.graph.get("scalar_model").config["value"]
    value -= lr
    ctx.graph.mutate_node("scalar_model", value=value)
    return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}


def main() -> None:
    client = OllamaNativeLLMClient(
        OllamaConfig(
            model=os.environ.get("WETRAIN_OLLAMA_MODEL", os.environ.get("WETRAIN_LLM_MODEL", "qwen3:4b")),
            base_url=os.environ.get("WETRAIN_OLLAMA_BASE_URL", "http://127.0.0.1:11434/api"),
            timeout_seconds=float(os.environ.get("WETRAIN_OLLAMA_TIMEOUT_SECONDS", "120")),
            max_tokens=int(os.environ.get("WETRAIN_OLLAMA_MAX_TOKENS", "128")),
            think=False,
        )
    )
    result = (
        Experiment("local-llm-advisor-demo")
        .model("scalar_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=3)
        .agent(LLMAdvisorAgent(client=client))
        .runtime(training_step)
        .run()
    )
    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss')}")
    print(f"learning_rate={result.graph.get('optimizer').config['learning_rate']}")


if __name__ == "__main__":
    main()
