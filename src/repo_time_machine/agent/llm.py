"""Optional answer synthesis. A failed request never switches providers."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

import requests

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "qwen2.5-coder:7b"


@dataclass
class LLMResponse:
    text: str
    model: str
    used_llm: bool


class LLMProvider(Protocol):
    def generate(self, prompt: str, model: str) -> str: ...


def _post(base: str, path: str, payload: dict, headers: dict) -> dict:
    url = urlsplit(base)
    if (
        url.scheme not in {"https", "http"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or "\\" in base
    ):
        raise ValueError("Invalid provider base URL")
    if headers and url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS for remote API keys")
    response = requests.post(
        base.rstrip("/") + path, json=payload, headers=headers, timeout=120, allow_redirects=False
    )
    if not 200 <= response.status_code < 300:
        raise requests.HTTPError()
    return response.json()


class OllamaProvider:
    def generate(self, prompt: str, model: str) -> str:
        base = os.getenv("RTM_LLM_BASE_URL") or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        if "://" not in base:
            base = "http://" + base
        payload = {"model": model, "prompt": prompt, "stream": False}
        return _post(base, "/api/generate", payload, {})["response"]


class OpenAICompatibleProvider:
    def generate(self, prompt: str, model: str) -> str:
        base = os.getenv("RTM_LLM_BASE_URL")
        key = os.getenv("RTM_LLM_API_KEY")
        if not base and not key:
            raise ValueError("Missing OpenAI key")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        body = _post(base or "https://api.openai.com/v1", "/chat/completions", payload, headers)
        return body["choices"][0]["message"]["content"]


class AnthropicProvider:
    def generate(self, prompt: str, model: str) -> str:
        base = os.getenv("RTM_LLM_BASE_URL") or "https://api.anthropic.com/v1"
        key = os.getenv("RTM_LLM_API_KEY")
        if not key:
            raise ValueError("Missing Anthropic key")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        payload = {
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = _post(base, "/messages", payload, headers)
        return "\n".join(block["text"] for block in body["content"] if block["type"] == "text")


_PROVIDERS: dict[str, LLMProvider] = {
    "ollama": OllamaProvider(),
    "openai": OpenAICompatibleProvider(),
    "anthropic": AnthropicProvider(),
}


def provider_name(provider: str | None) -> str:
    return provider or os.getenv("RTM_LLM_PROVIDER") or "ollama"


def generate(prompt: str, model: str = DEFAULT_MODEL, provider: str | None = None) -> LLMResponse:
    name = provider_name(provider)
    configured = os.getenv("RTM_LLM_PROVIDER")
    try:
        if (
            configured
            and configured != name
            and (os.getenv("RTM_LLM_BASE_URL") or os.getenv("RTM_LLM_API_KEY"))
        ):
            raise ValueError("Provider does not match configured endpoint")
        text = _PROVIDERS[name].generate(prompt, model).strip()
        return LLMResponse(text=text, model=model, used_llm=bool(text))
    except (requests.RequestException, ValueError, LookupError, TypeError, AttributeError):
        # Exception messages can contain request URLs, headers or repository excerpts.
        logger.warning("Answer synthesis unavailable; returning evidence only")
        return LLMResponse(text="", model=model, used_llm=False)
