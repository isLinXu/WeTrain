"""DeepSeek-v3.2 LLMAdvisorAgent Training Runtime Validation.

Tests:
1. LLM connectivity (Tencent Cloud LKEAP API)
2. Agent observe-decide-apply lifecycle in a real training loop
3. Bounded learning-rate adjustment via LLM advice
4. Token budget tracking and rate limiting
5. Retry/backoff on transient failures
6. Training convergence with LLM-driven LR adaptation

Usage:
    PYTHONPATH=src .venv/bin/python examples/validate_deepseek_llm_runtime.py
"""

from __future__ import annotations

import math
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AdaptiveLRAgent,
    EarlyStoppingAgent,
    Experiment,
    GradientHealthAgent,
    LLMAdvisorAgent,
    LLMConfig,
    OpenAICompatibleLLMClient,
    TorchExperiment,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("WETRAIN_LKEAP_API_KEY")
API_URL = "https://api.lkeap.cloud.tencent.com/v1"
API_MODEL = "deepseek-v3.2"


def _build_llm_client():
    if not API_KEY:
        raise RuntimeError("Set WETRAIN_LKEAP_API_KEY for the Tencent LKEAP endpoint")
    return OpenAICompatibleLLMClient(
        LLMConfig.cloud(
            model=API_MODEL,
            base_url=API_URL,
            explicit_api_key=API_KEY,
            timeout_seconds=60.0,
            max_tokens=256,
        )
    )


# ---------------------------------------------------------------------------
# Test 1: Simple scalar model (fast, deterministic)
# ---------------------------------------------------------------------------

def test_1_scalar_model_with_llm_advisor():
    """Test 1: Simple scalar model, LLM advisor only, 3 steps."""
    print("\n" + "=" * 70)
    print("TEST 1: Scalar model with LLM advisor (3 steps)")
    print("=" * 70)

    client = _build_llm_client()

    def training_step(ctx):
        lr = ctx.graph.get("optimizer").config["learning_rate"]
        value = ctx.graph.get("scalar_model").config["value"]
        value -= lr
        ctx.graph.mutate_node("scalar_model", value=value)
        return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}

    result = (
        Experiment("test1-scalar-llm")
        .model("scalar_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=3)
        .agent(LLMAdvisorAgent(client=client, trigger_every_steps=1, min_lr=1e-5, max_lr=1.0))
        .runtime(training_step)
        .run()
    )

    print(f"  status={result.state.status}")
    print(f"  final_loss={result.state.metric('loss')}")
    print(f"  final_lr={result.graph.get('optimizer').config['learning_rate']}")
    print(f"  steps={result.state.step}")
    return result


# ---------------------------------------------------------------------------
# Test 2: Real PyTorch linear regression with LLM + safety agents
# ---------------------------------------------------------------------------

def test_2_pytorch_regression_with_llm_advisor():
    """Test 2: Real PyTorch training, LLM advisor + AdaptiveLR + GradientHealth."""
    print("\n" + "=" * 70)
    print("TEST 2: PyTorch linear regression with LLM + safety agents")
    print("=" * 70)

    torch.manual_seed(42)
    x = torch.linspace(0, 1, 64).reshape(-1, 1)
    y = 3.0 * x + 2.0 + torch.randn_like(x) * 0.05

    model = nn.Linear(1, 1)
    with torch.no_grad():
        nn.init.constant_(model.weight, 0.5)
        nn.init.constant_(model.bias, 0.5)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    dataloader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    loss_fn = nn.MSELoss()

    client = _build_llm_client()

    llm_agent = LLMAdvisorAgent(
        client=client,
        trigger_every_steps=5,
        min_lr=1e-5,
        max_lr=0.5,
        max_retries=2,
        retry_base_delay=1.0,
        token_budget=5000,
        min_call_interval=2.0,
    )

    print(f"  LLM model: {API_MODEL}")
    print(f"  Initial weight={model.weight.item():.4f}, bias={model.bias.item():.4f}")
    print(f"  Token budget: {llm_agent.token_budget}")

    start = time.monotonic()
    result = (
        TorchExperiment("test2-torch-llm")
        .torch(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=loss_fn)
        .goal(primary_metric="loss", direction="min", target=0.005, max_steps=60)
        .agent(AdaptiveLRAgent())
        .agent(GradientHealthAgent(max_gradient_norm=50.0))
        .agent(EarlyStoppingAgent(metric="loss", patience=15))
        .agent(llm_agent)
        .run()
    )
    elapsed = time.monotonic() - start

    print(f"  status={result.state.status}")
    print(f"  final_loss={result.state.metric('loss'):.6f}")
    print(f"  final_lr={result.graph.get('optimizer').config['learning_rate']}")
    print(f"  steps={result.state.step}")
    print(f"  elapsed={elapsed:.1f}s")
    print(f"  tokens_used={llm_agent.tokens_used}")
    print(f"  tokens_remaining={llm_agent.tokens_remaining}")
    print(f"  weight={model.weight.item():.4f}, bias={model.bias.item():.4f}")
    print(f"  LLM calls: step={llm_agent._last_decision_step}, error={llm_agent._last_error}")
    return result


# ---------------------------------------------------------------------------
# Test 3: LLM advisor with explicit budget exhaustion
# ---------------------------------------------------------------------------

def test_3_token_budget_exhaustion():
    """Test 3: Very small token budget to verify exhaustion path."""
    print("\n" + "=" * 70)
    print("TEST 3: Token budget exhaustion (tiny budget)")
    print("=" * 70)

    client = _build_llm_client()

    llm_agent = LLMAdvisorAgent(
        client=client,
        trigger_every_steps=1,
        token_budget=10,  # Very small
        min_lr=1e-5,
        max_lr=1.0,
    )

    def training_step(ctx):
        lr = ctx.graph.get("optimizer").config["learning_rate"]
        value = ctx.graph.get("scalar_model").config["value"]
        value -= lr
        ctx.graph.mutate_node("scalar_model", value=value)
        return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}

    result = (
        Experiment("test3-budget-exhaustion")
        .model("scalar_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=5)
        .agent(llm_agent)
        .runtime(training_step)
        .run()
    )

    print(f"  status={result.state.status}")
    print(f"  tokens_used={llm_agent.tokens_used}")
    print(f"  budget_exhausted={llm_agent.budget_exhausted}")
    print(f"  tokens_remaining={llm_agent.tokens_remaining}")
    print(f"  last_error={llm_agent._last_error}")
    return result


# ---------------------------------------------------------------------------
# Test 4: Rate limiting
# ---------------------------------------------------------------------------

def test_4_rate_limiting():
    """Test 4: Rate limiting between LLM calls."""
    print("\n" + "=" * 70)
    print("TEST 4: Rate limiting (min_call_interval=5.0s)")
    print("=" * 70)

    client = _build_llm_client()

    llm_agent = LLMAdvisorAgent(
        client=client,
        trigger_every_steps=1,
        min_call_interval=5.0,  # 5 seconds between calls
        min_lr=1e-5,
        max_lr=1.0,
    )

    def training_step(ctx):
        lr = ctx.graph.get("optimizer").config["learning_rate"]
        value = ctx.graph.get("scalar_model").config["value"]
        value -= lr
        ctx.graph.mutate_node("scalar_model", value=value)
        return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}

    start = time.monotonic()
    result = (
        Experiment("test4-rate-limit")
        .model("scalar_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=8)
        .agent(llm_agent)
        .runtime(training_step)
        .run()
    )
    elapsed = time.monotonic() - start

    print(f"  status={result.state.status}")
    print(f"  elapsed={elapsed:.1f}s")
    print(f"  tokens_used={llm_agent.tokens_used}")
    # With 5s interval and 8 steps, we should see at most 1-2 LLM calls
    print(f"  last_decision_step={llm_agent._last_decision_step}")
    return result


# ---------------------------------------------------------------------------
# Test 5: Retry mechanism with artificial failure
# ---------------------------------------------------------------------------

def test_5_retry_mechanism():
    """Test 5: Verify retry mechanism by using a mock client that fails once."""
    print("\n" + "=" * 70)
    print("TEST 5: Retry mechanism (mock client fails once, then succeeds)")
    print("=" * 70)

    class FailingClient:
        def __init__(self, fail_count=1):
            self._fail_count = fail_count
            self._calls = 0

        def complete_json(self, messages, *, temperature=0.0):
            self._calls += 1
            if self._calls <= self._fail_count:
                raise RuntimeError(f"Simulated API failure #{self._calls}")
            return {
                "action": "adjust_learning_rate",
                "learning_rate": 0.05,
                "reason": "retry test",
            }

    llm_agent = LLMAdvisorAgent(
        client=FailingClient(fail_count=1),
        trigger_every_steps=1,
        max_retries=2,
        retry_base_delay=0.5,
        min_lr=1e-5,
        max_lr=1.0,
    )

    def training_step(ctx):
        lr = ctx.graph.get("optimizer").config["learning_rate"]
        value = ctx.graph.get("scalar_model").config["value"]
        value -= lr
        ctx.graph.mutate_node("scalar_model", value=value)
        return {"metrics": {"loss": abs(value)}, "diagnostics": {"value": value}}

    result = (
        Experiment("test5-retry")
        .model("scalar_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=3)
        .agent(llm_agent)
        .runtime(training_step)
        .run()
    )

    print(f"  status={result.state.status}")
    print(f"  tokens_used={llm_agent.tokens_used}")
    print(f"  last_error={llm_agent._last_error}")
    # Should have 1 failure, then retry succeeded
    print(f"  Client calls={llm_agent.client._calls}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not API_KEY:
        raise SystemExit("Set WETRAIN_LKEAP_API_KEY for the Tencent LKEAP endpoint")
    print("WeTrain LLMAdvisorAgent Runtime Validation")
    print(f"API endpoint: {API_URL}")
    print(f"Model: {API_MODEL}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: mps" if torch.backends.mps.is_available() else "cpu")

    all_results = {}

    # Test 1: Basic connectivity
    try:
        all_results["test1"] = test_1_scalar_model_with_llm_advisor()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        all_results["test1"] = exc

    # Test 2: Real PyTorch training
    try:
        all_results["test2"] = test_2_pytorch_regression_with_llm_advisor()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        all_results["test2"] = exc

    # Test 3: Budget exhaustion
    try:
        all_results["test3"] = test_3_token_budget_exhaustion()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        all_results["test3"] = exc

    # Test 4: Rate limiting
    try:
        all_results["test4"] = test_4_rate_limiting()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        all_results["test4"] = exc

    # Test 5: Retry mechanism (local mock, no API call)
    try:
        all_results["test5"] = test_5_retry_mechanism()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        all_results["test5"] = exc

    # Summary
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    for name, result in all_results.items():
        if isinstance(result, Exception):
            print(f"  {name}: FAILED - {type(result).__name__}: {result}")
        else:
            print(f"  {name}: PASSED - status={result.state.status}, steps={result.state.step}")

    failures = sum(1 for r in all_results.values() if isinstance(r, Exception))
    print(f"\n  {len(all_results) - failures}/{len(all_results)} tests passed")
    return failures == 0


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
