"""Call the configured LLM for answer generation."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from voice_assistant.providers import LLMClient
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError


async def call_llm(
    state: Dict[str, Any],
    settings: AssistantSettings,
    llm: LLMClient,
) -> Dict[str, Any]:
    messages = state.get("answer_messages") or []
    try:
        text = await llm.complete(messages=messages)
        return {"draft_response_text": text}
    except ProviderConfigurationError:
        return {"draft_response_text": str(settings.prompts.get("llm_unconfigured_response") or "")}
    except ProviderRequestError:
        return {"draft_response_text": str(settings.prompts.get("llm_error_response") or "")}


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('draft_response_text') or ''))} chars draft"
