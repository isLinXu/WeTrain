from __future__ import annotations

from wetrain import Experiment, LLMAdvisorAgent, LLMConfig, OpenAICompatibleLLMClient


def training_step(ctx):
    lr = ctx.graph.get("optimizer").config["learning_rate"]
    value = ctx.graph.get("scalar_model").config["value"]
    value -= lr
    ctx.graph.mutate_node("scalar_model", value=value)
    return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}


def main() -> None:
    client = OpenAICompatibleLLMClient(
        LLMConfig.cloud(
            model="deepseek-v3.2",
            base_url="https://api.lkeap.cloud.tencent.com/v1",
            api_key_env="WETRAIN_LLM_API_KEY",
        )
    )
    result = (
        Experiment("deepseek-llm-advisor-demo")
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
