"""OpenAI-compatible chat-completion client for Groq, Gemini, or local gateways."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx

from voice_assistant.config import LLMSettings


class ProviderConfigurationError(RuntimeError):
    """Raised when a required provider setting is absent."""


class ProviderRequestError(RuntimeError):
    """Raised when a provider request fails."""


class LLMClient:
    """Small async client for OpenAI-compatible chat completions."""

    def __init__(self, settings: LLMSettings):
        self.settings = settings

    def ensure_configured(self) -> None:
        if not self.settings.api_key:
            raise ProviderConfigurationError(
                f"LLM API key is not configured for provider '{self.settings.provider}'."
            )
        if not self.settings.model:
            raise ProviderConfigurationError("LLM model is not configured.")

    async def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        self.ensure_configured()
        payload: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
        }
        data = await self._post_chat(payload)
        return _extract_chat_text(data)

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> Dict[str, Any]:
        self.ensure_configured()
        payload: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.settings.json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            data = await self._post_chat(payload)
        except ProviderRequestError:
            if not self.settings.json_mode:
                raise
            fallback_payload = dict(payload)
            fallback_payload.pop("response_format", None)
            data = await self._post_chat(fallback_payload)
        text = _extract_chat_text(data)
        return _parse_json_object(text)

    async def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.settings.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:800] if exc.response is not None else ""
            raise ProviderRequestError(
                f"LLM request failed with HTTP {exc.response.status_code}: {body}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"LLM request failed: {exc}") from exc


def _extract_chat_text(data: Dict[str, Any]) -> str:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderRequestError(f"Unexpected LLM response shape: {data}") from exc

    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_json_object(text: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    json_text = _extract_json_object_text(text)
    if json_text:
        parsed = json.loads(json_text)
        if isinstance(parsed, dict):
            return parsed

    raise ProviderRequestError(f"Expected JSON object from LLM, got: {text[:500]}")


def _extract_json_object_text(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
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
                return text[start : index + 1]
    return None
