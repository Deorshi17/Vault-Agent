"""Ask the LLM reviewer to revise the draft."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.providers import LLMClient
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError


async def llm_review(
    state: Dict[str, Any],
    llm: LLMClient,
) -> Dict[str, Any]:
    try:
        text = await llm.complete(messages=state.get("review_messages") or [], temperature=0.0)
        return {"reviewed_text": text.strip(), "review_route": "reviewed"}
    except (ProviderConfigurationError, ProviderRequestError):
        return {"reviewed_text": "", "review_route": "draft"}


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('reviewed_text') or ''))} chars reviewed"
