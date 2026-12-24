#!/usr/bin/env python3
"""
Unified local Qwen LLM client supporting both:
  - Ollama native API (api_type: "ollama" -> POST /api/generate)
  - OpenAI-compatible vLLM / LiteLLM API (api_type: "openai" -> POST /v1/chat/completions)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import requests


class LLMError(RuntimeError):
    """Raised when the configured local LLM endpoint fails or returns empty output."""


def generate_text(
    llm_cfg: Dict[str, Any],
    prompt: str,
    system: str = "",
    temperature: Optional[float] = None,
) -> str:
    """Call the configured local Qwen endpoint and return the generated text."""
    api_type = llm_cfg["api_type"]
    base_url = llm_cfg["base_url"].rstrip("/")
    model = llm_cfg["model"]
    temp = llm_cfg["temperature"] if temperature is None else temperature
    timeout = int(llm_cfg.get("timeout_sec", 600))

    if api_type == "ollama":
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_ctx": int(llm_cfg.get("num_ctx", 131072)),
            },
        }
        url = f"{base_url}/api/generate"
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise LLMError(f"Ollama request to {url} failed: {exc}") from exc
        text = (data.get("response") or "").strip()
        if not text:
            raise LLMError(f"Ollama returned an empty response for model {model!r}.")
        return text

    if api_type == "openai":
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temp,
        }
        headers = {"Content-Type": "application/json"}
        api_key = llm_cfg.get("api_key") or ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = base_url if base_url.endswith("/v1/chat/completions") else f"{base_url}/v1/chat/completions"
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise LLMError(f"OpenAI-compatible LLM request to {url} failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMError(f"OpenAI-compatible endpoint returned no choices for model {model!r}.")
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMError(f"OpenAI-compatible endpoint returned empty content for model {model!r}.")
        return text

    raise LLMError(f"Unsupported llm.api_type: {api_type!r}")
