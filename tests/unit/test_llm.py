from __future__ import annotations

import json

import pytest

from wetrain import LLMConfig, LLMMessage, OllamaConfig, OllamaNativeLLMClient, OpenAICompatibleLLMClient
from wetrain.orchestration.llm import _is_reasoning_model, _resolve_max_tokens


def test_reasoning_model_detection_matches_model_components_only() -> None:
    assert _is_reasoning_model("deepseek-v3.2")
    assert _is_reasoning_model("deepseek-r1:7b")
    assert _is_reasoning_model("openai/o1-mini")
    assert _is_reasoning_model("qwen/qwq-32b")
    assert not _is_reasoning_model("model-v1o1x")
    assert not _is_reasoning_model("ordinary-reasoningless-model")


def test_reasoning_model_token_budget_is_raised_without_affecting_other_models() -> None:
    assert _resolve_max_tokens("deepseek-v3.2", None) == 1024
    assert _resolve_max_tokens("openai/o3-mini", 128) == 1024
    assert _resolve_max_tokens("openai/o1", 4096) == 4096
    assert _resolve_max_tokens("qwen3:4b", 128) == 128


def test_llm_config_reads_default_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WETRAIN_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("WETRAIN_LLM_MODEL", "qwen3:4b")
    monkeypatch.setenv("WETRAIN_LLM_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("WETRAIN_LLM_MAX_TOKENS", "64")

    config = LLMConfig()

    assert config.base_url == "http://127.0.0.1:11434/v1"
    assert config.model == "qwen3:4b"
    assert config.timeout_seconds == 90.0
    assert config.max_tokens == 64
    assert config.api_key is None


def test_llm_config_requires_api_key_for_cloud_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WETRAIN_LLM_API_KEY", raising=False)
    config = LLMConfig(base_url="https://example.test/v1", model="cloud-model")

    with pytest.raises(ValueError, match="Missing LLM API key"):
        _ = config.api_key


def test_llm_config_allows_local_endpoint_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WETRAIN_LLM_API_KEY", raising=False)
    config = LLMConfig.local(model="qwen3:4b")

    assert config.base_url == "http://127.0.0.1:11434/v1"
    assert config.model == "qwen3:4b"
    assert config.api_key is None
    assert config.auth_headers() == {}


def test_llm_config_can_force_local_api_key_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WETRAIN_LLM_API_KEY", raising=False)
    config = LLMConfig.local(model="qwen3:4b", require_api_key=True)

    with pytest.raises(ValueError, match="Missing LLM API key"):
        _ = config.api_key


def test_openai_compatible_client_omits_authorization_when_key_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):  # noqa: ANN001
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"action\\":\\"none\\"}"}}]}'

    def fake_urlopen(http_request, timeout):  # noqa: ANN001
        captured["headers"] = dict(http_request.header_items())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("wetrain.orchestration.llm.request.urlopen", fake_urlopen)
    client = OpenAICompatibleLLMClient(LLMConfig.local(model="qwen3:4b", timeout_seconds=120))

    content = client.complete([LLMMessage(role="user", content="return json")])

    assert content == '{"action":"none"}'
    assert captured["timeout"] == 120
    assert "Authorization" not in captured["headers"]


def test_openai_compatible_client_sends_max_tokens_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):  # noqa: ANN001
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"action\\":\\"none\\"}"}}]}'

    def fake_urlopen(http_request, timeout):  # noqa: ANN001
        captured["payload"] = json.loads(http_request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("wetrain.orchestration.llm.request.urlopen", fake_urlopen)
    client = OpenAICompatibleLLMClient(LLMConfig.local(model="qwen3:4b", max_tokens=48))

    client.complete([LLMMessage(role="user", content="return json")])

    assert captured["payload"]["max_tokens"] == 48


def test_openai_compatible_client_falls_back_to_reasoning_content(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):  # noqa: ANN001
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"", "reasoning_content":"{\\"action\\":\\"none\\"}"}}]}'

    monkeypatch.setattr("wetrain.orchestration.llm.request.urlopen", lambda http_request, timeout: FakeResponse())
    client = OpenAICompatibleLLMClient(LLMConfig.local(model="deepseek-r1", max_tokens=128))

    assert client.complete_json([LLMMessage(role="user", content="return json")]) == {"action": "none"}


def test_openai_compatible_client_sends_authorization_when_key_is_present(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):  # noqa: ANN001
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"action\\":\\"none\\"}"}}]}'

    def fake_urlopen(http_request, timeout):  # noqa: ANN001
        captured["headers"] = dict(http_request.header_items())
        return FakeResponse()

    monkeypatch.setenv("CLOUD_LLM_KEY", "secret-key")
    monkeypatch.setattr("wetrain.orchestration.llm.request.urlopen", fake_urlopen)
    client = OpenAICompatibleLLMClient(
        LLMConfig(base_url="https://example.test/v1", model="cloud-model", api_key_env="CLOUD_LLM_KEY")
    )

    client.complete([LLMMessage(role="user", content="return json")])

    assert captured["headers"]["Authorization"] == "Bearer secret-key"


def test_complete_json_extracts_object_from_local_model_reasoning_text() -> None:
    client = OpenAICompatibleLLMClient(LLMConfig.local())
    client.complete = lambda messages, **kwargs: '<think>skip this</think>\n{"action":"none"}'  # type: ignore[method-assign]

    assert client.complete_json([LLMMessage(role="user", content="return json")]) == {"action": "none"}


def test_complete_json_extracts_object_from_markdown_fence() -> None:
    client = OpenAICompatibleLLMClient(LLMConfig.local())
    client.complete = lambda messages, **kwargs: '```json\n{"action":"none"}\n```'  # type: ignore[method-assign]

    assert client.complete_json([LLMMessage(role="user", content="return json")]) == {"action": "none"}


def test_complete_json_rejects_outputs_without_json_object() -> None:
    client = OpenAICompatibleLLMClient(LLMConfig.local())
    client.complete = lambda messages, **kwargs: "no structured data here"  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="JSON object"):
        client.complete_json([LLMMessage(role="user", content="return json")])


def test_ollama_config_defaults_to_native_local_api() -> None:
    config = OllamaConfig()

    assert config.base_url == "http://127.0.0.1:11434/api"
    assert config.model == "qwen3:4b"
    assert config.max_tokens == 128
    assert config.think is False


def test_ollama_native_client_sends_chat_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):  # noqa: ANN001
            return None

        def read(self) -> bytes:
            return b'{"message":{"role":"assistant","content":"{\\"action\\":\\"none\\"}"}}'

    def fake_urlopen(http_request, timeout):  # noqa: ANN001
        captured["url"] = http_request.full_url
        captured["payload"] = json.loads(http_request.data.decode("utf-8"))
        captured["headers"] = dict(http_request.header_items())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("wetrain.orchestration.llm.request.urlopen", fake_urlopen)
    client = OllamaNativeLLMClient(
        OllamaConfig(
            model="qwen3:4b",
            base_url="http://127.0.0.1:11434/api",
            timeout_seconds=99,
            max_tokens=32,
            think=False,
        )
    )

    content = client.complete(
        [LLMMessage(role="system", content="json only"), LLMMessage(role="user", content="return none")],
        response_format={"type": "json_object"},
    )

    assert content == '{"action":"none"}'
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 99
    assert captured["payload"]["model"] == "qwen3:4b"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["think"] is False
    assert captured["payload"]["format"] == "json"
    assert captured["payload"]["options"]["num_predict"] == 32
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": "json only"},
        {"role": "user", "content": "return none"},
    ]
    assert "Authorization" not in captured["headers"]


def test_ollama_native_complete_json_extracts_reasoning_text() -> None:
    client = OllamaNativeLLMClient(OllamaConfig())
    client.complete = lambda messages, **kwargs: "<think>skip</think>\n{\"action\":\"none\"}"  # type: ignore[method-assign]

    assert client.complete_json([LLMMessage(role="user", content="return json")]) == {"action": "none"}
