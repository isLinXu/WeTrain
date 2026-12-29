"""Compatibility re-export shim for wetrain.orchestration.llm."""

from __future__ import annotations

from urllib import error, request

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.llm import (
    DEFAULT_LLM_API_KEY_ENV,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_BASE_URL_ENV,
    DEFAULT_LLM_MAX_TOKENS_ENV,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_MODEL_ENV,
    DEFAULT_LLM_TIMEOUT_ENV,
    DEFAULT_LOCAL_LLM_BASE_URL,
    DEFAULT_LOCAL_LLM_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL_ENV,
    DEFAULT_OLLAMA_MAX_TOKENS_ENV,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_ENV,
    DEFAULT_OLLAMA_TIMEOUT_ENV,
    REASONING_MODEL_MIN_TOKENS,
    REASONING_MODEL_PATTERNS,
    LLMConfig,
    LLMMessage,
    OllamaConfig,
    OllamaNativeLLMClient,
    OpenAICompatibleLLMClient,
    _is_reasoning_model,
    _resolve_max_tokens,
)

__all__ = [
    "error",
    "request",
    "DEFAULT_LLM_API_KEY_ENV",
    "DEFAULT_LLM_BASE_URL",
    "DEFAULT_LLM_BASE_URL_ENV",
    "DEFAULT_LLM_MAX_TOKENS_ENV",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_MODEL_ENV",
    "DEFAULT_LLM_TIMEOUT_ENV",
    "DEFAULT_LOCAL_LLM_BASE_URL",
    "DEFAULT_LOCAL_LLM_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_BASE_URL_ENV",
    "DEFAULT_OLLAMA_MAX_TOKENS_ENV",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_MODEL_ENV",
    "DEFAULT_OLLAMA_TIMEOUT_ENV",
    "LLMConfig",
    "LLMMessage",
    "OllamaConfig",
    "OllamaNativeLLMClient",
    "OpenAICompatibleLLMClient",
    "REASONING_MODEL_MIN_TOKENS",
    "REASONING_MODEL_PATTERNS",
    "_is_reasoning_model",
    "_resolve_max_tokens",
]

_warn_flat_shim_import("wetrain.llm", "wetrain.orchestration.llm")
del _warn_flat_shim_import
