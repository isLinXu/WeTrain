from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib import request
from urllib.parse import urlparse

DEFAULT_LLM_BASE_URL = "https://api.lkeap.cloud.tencent.com/v1"
DEFAULT_LLM_MODEL = "deepseek-v3.2"
DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_LLM_MODEL = "qwen3:4b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/api"
DEFAULT_OLLAMA_MODEL = DEFAULT_LOCAL_LLM_MODEL
DEFAULT_LLM_API_KEY_ENV = "WETRAIN_LLM_API_KEY"
DEFAULT_LLM_BASE_URL_ENV = "WETRAIN_LLM_BASE_URL"
DEFAULT_LLM_MODEL_ENV = "WETRAIN_LLM_MODEL"
DEFAULT_LLM_TIMEOUT_ENV = "WETRAIN_LLM_TIMEOUT_SECONDS"
DEFAULT_LLM_MAX_TOKENS_ENV = "WETRAIN_LLM_MAX_TOKENS"
DEFAULT_OLLAMA_BASE_URL_ENV = "WETRAIN_OLLAMA_BASE_URL"
DEFAULT_OLLAMA_MODEL_ENV = "WETRAIN_OLLAMA_MODEL"
DEFAULT_OLLAMA_TIMEOUT_ENV = "WETRAIN_OLLAMA_TIMEOUT_SECONDS"
DEFAULT_OLLAMA_MAX_TOKENS_ENV = "WETRAIN_OLLAMA_MAX_TOKENS"

# P1 fix: reasoning models (DeepSeek-v3.2, o1, R1, etc.) need a large token
# budget because the chain-of-thought reasoning phase consumes tokens before
# the final content is emitted. With a small max_tokens (e.g. 128) the budget
# is exhausted during reasoning, resulting in an empty content string.
# This set maps known reasoning model name fragments to their recommended
# minimum max_tokens.
REASONING_MODEL_PATTERNS = (
    "deepseek-v3",      # DeepSeek-v3.2 and variants
    "deepseek-r1",      # DeepSeek-R1
    "o1",               # OpenAI o1 series
    "o3",               # OpenAI o3 series
    "o4",               # OpenAI o4 series
    "qwq",              # Qwen QwQ reasoning model
    "reasoning",        # generic reasoning model naming
)

REASONING_MODEL_MIN_TOKENS = 1024

_REASONING_MODEL_REGEXES = tuple(
    re.compile(rf"(?:^|[-_/:.]){re.escape(pattern)}(?:$|[-_/:.])")
    for pattern in REASONING_MODEL_PATTERNS
)


def _is_reasoning_model(model_name: str) -> bool:
    """Check whether a model name matches a known reasoning model pattern.

    Match model-name components instead of arbitrary substrings: ``model-v1o1x``
    should not be treated as an OpenAI o1 model, while names such as
    ``openai/o1-mini`` and ``deepseek-r1:7b`` should match.
    """
    name_lower = model_name.strip().lower()
    return any(pattern.search(name_lower) for pattern in _REASONING_MODEL_REGEXES)


def _resolve_max_tokens(model: str, max_tokens: int | None) -> int | None:
    """Auto-raise max_tokens for reasoning models if it is too small.

    P1 fix: When max_tokens is None or < REASONING_MODEL_MIN_TOKENS and the
    model is a reasoning model, return REASONING_MODEL_MIN_TOKENS. This
    prevents empty-content responses caused by reasoning consuming the
    entire token budget.
    """
    if not _is_reasoning_model(model):
        return max_tokens
    if max_tokens is None or max_tokens < REASONING_MODEL_MIN_TOKENS:
        return REASONING_MODEL_MIN_TOKENS
    return max_tokens


def _env_or_default(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _first_env_or_default(names: tuple[str, ...], default: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _timeout_from_env() -> float:
    return _float_from_env(DEFAULT_LLM_TIMEOUT_ENV, default=30.0)


def _float_from_env(name: str, *, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number of seconds.") from exc


def _float_from_env_chain(names: tuple[str, ...], *, default: float) -> float:
    for name in names:
        value = os.environ.get(name)
        if value is None or value.strip() == "":
            continue
        return _float_from_env(name, default=default)
    return default


def _optional_int_from_env(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than 0.")
    return parsed


def _optional_int_from_env_chain(names: tuple[str, ...], *, default: int | None = None) -> int | None:
    for name in names:
        value = os.environ.get(name)
        if value is None or value.strip() == "":
            continue
        return _optional_int_from_env(name)
    return default


def _is_local_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = parsed.hostname or ""
    return host in {"127.0.0.1", "localhost", "::1"}


def _extract_json_object(content: str) -> str:
    start = content.find("{")
    if start < 0:
        raise ValueError("LLM response did not contain a JSON object.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return content[start : index + 1]
    raise ValueError("LLM response did not contain a complete JSON object.")


def _loads_json_object(content: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = json.loads(_extract_json_object(content))
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object.")
    return parsed


@dataclass(slots=True)
class LLMConfig:
    model: str = field(default_factory=lambda: _env_or_default(DEFAULT_LLM_MODEL_ENV, DEFAULT_LLM_MODEL))
    base_url: str = field(default_factory=lambda: _env_or_default(DEFAULT_LLM_BASE_URL_ENV, DEFAULT_LLM_BASE_URL))
    api_key_env: str | None = DEFAULT_LLM_API_KEY_ENV
    timeout_seconds: float = field(default_factory=_timeout_from_env)
    max_tokens: int | None = field(default_factory=lambda: _optional_int_from_env(DEFAULT_LLM_MAX_TOKENS_ENV))
    explicit_api_key: str | None = None
    require_api_key: bool | None = None

    def __post_init__(self) -> None:
        # P1 fix: auto-raise max_tokens for reasoning models to avoid empty
        # content responses (reasoning phase consumes the token budget).
        self.max_tokens = _resolve_max_tokens(self.model, self.max_tokens)

    @classmethod
    def local(
        cls,
        *,
        model: str = DEFAULT_LOCAL_LLM_MODEL,
        base_url: str = DEFAULT_LOCAL_LLM_BASE_URL,
        timeout_seconds: float = 120.0,
        max_tokens: int | None = 128,
        api_key_env: str | None = DEFAULT_LLM_API_KEY_ENV,
        explicit_api_key: str | None = None,
        require_api_key: bool = False,
    ) -> "LLMConfig":
        return cls(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            explicit_api_key=explicit_api_key,
            require_api_key=require_api_key,
        )

    @classmethod
    def cloud(
        cls,
        *,
        model: str = DEFAULT_LLM_MODEL,
        base_url: str = DEFAULT_LLM_BASE_URL,
        api_key_env: str | None = DEFAULT_LLM_API_KEY_ENV,
        explicit_api_key: str | None = None,
        timeout_seconds: float = 30.0,
        max_tokens: int | None = None,
    ) -> "LLMConfig":
        return cls(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            explicit_api_key=explicit_api_key,
            require_api_key=True,
        )

    @property
    def api_key(self) -> str | None:
        if self.explicit_api_key:
            return self.explicit_api_key
        value = os.environ.get(self.api_key_env) if self.api_key_env is not None else None
        if not value and self.requires_api_key():
            key_name = self.api_key_env or "an explicit API key"
            raise ValueError(f"Missing LLM API key. Set {key_name} in the environment.")
        if not value:
            return None
        return value

    def requires_api_key(self) -> bool:
        if self.require_api_key is not None:
            return self.require_api_key
        return not _is_local_base_url(self.base_url)

    def auth_headers(self) -> dict[str, str]:
        api_key = self.api_key
        if not api_key:
            return {}
        return {"Authorization": f"Bearer {api_key}"}


@dataclass(slots=True)
class OllamaConfig:
    model: str = field(
        default_factory=lambda: _first_env_or_default(
            (DEFAULT_OLLAMA_MODEL_ENV, DEFAULT_LLM_MODEL_ENV),
            DEFAULT_OLLAMA_MODEL,
        )
    )
    base_url: str = field(default_factory=lambda: _env_or_default(DEFAULT_OLLAMA_BASE_URL_ENV, DEFAULT_OLLAMA_BASE_URL))
    timeout_seconds: float = field(
        default_factory=lambda: _float_from_env_chain(
            (DEFAULT_OLLAMA_TIMEOUT_ENV, DEFAULT_LLM_TIMEOUT_ENV),
            default=120.0,
        )
    )
    max_tokens: int | None = field(
        default_factory=lambda: _optional_int_from_env_chain(
            (DEFAULT_OLLAMA_MAX_TOKENS_ENV, DEFAULT_LLM_MAX_TOKENS_ENV),
            default=128,
        )
    )
    think: bool | None = False
    keep_alive: str | int | None = None

    def __post_init__(self) -> None:
        # P1 fix: auto-raise max_tokens for reasoning models (e.g. qwq).
        self.max_tokens = _resolve_max_tokens(self.model, self.max_tokens)


@dataclass(slots=True)
class LLMMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class OpenAICompatibleLLMClient:
    """Minimal OpenAI-compatible chat client for training advisors."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        response_format: dict[str, str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [message.to_dict() for message in messages],
            "temperature": temperature,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens

        data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            url=f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                **self.config.auth_headers(),
            },
            method="POST",
        )
        with request.urlopen(http_request, timeout=self.config.timeout_seconds) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
        # P1 fix: reasoning models (DeepSeek-v3.2, o1, R1, etc.) return both
        # ``reasoning_content`` and ``content`` in the message. If ``content``
        # is empty (reasoning exhausted the token budget), fall back to
        # ``reasoning_content`` so the caller gets *something* to parse.
        message_obj = response_payload["choices"][0]["message"]
        content = str(message_obj.get("content") or "")
        if not content.strip():
            reasoning = message_obj.get("reasoning_content")
            if reasoning:
                content = str(reasoning)
        return content

    def complete_json(self, messages: list[LLMMessage], *, temperature: float = 0.0) -> dict[str, Any]:
        content = self.complete(
            messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return _loads_json_object(content)


class OllamaNativeLLMClient:
    """Native Ollama /api/chat client for local training advisors."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        response_format: dict[str, str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [message.to_dict() for message in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if self.config.think is not None:
            payload["think"] = self.config.think
        if response_format is not None and response_format.get("type") == "json_object":
            payload["format"] = "json"
        if self.config.max_tokens is not None:
            payload["options"]["num_predict"] = self.config.max_tokens
        if self.config.keep_alive is not None:
            payload["keep_alive"] = self.config.keep_alive

        data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            url=f"{self.config.base_url.rstrip('/')}/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(http_request, timeout=self.config.timeout_seconds) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
        message = response_payload.get("message", {})
        if isinstance(message, dict) and "content" in message:
            return str(message["content"])
        if "response" in response_payload:
            return str(response_payload["response"])
        return ""

    def complete_json(self, messages: list[LLMMessage], *, temperature: float = 0.0) -> dict[str, Any]:
        content = self.complete(
            messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return _loads_json_object(content)
