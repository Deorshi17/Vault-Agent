"""Ask the LLM to classify intent and clarification need."""

from __future__ import annotations

from typing import Any, Dict, List

from voice_assistant.config import AssistantSettings
from voice_assistant.prompting import compact_json, render_lines
from voice_assistant.providers import LLMClient
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError
from .intent_helpers import allowed_intents


async def llm_intent(
    state: Dict[str, Any],
    settings: AssistantSettings,
    llm: LLMClient,
) -> Dict[str, Any]:
    prompts = settings.prompts
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": render_lines(prompts.get("intent_router_system", []), {}),
        },
        {
            "role": "user",
            "content": render_lines(
                prompts.get("intent_router_user", []),
                {
                    "user_text": str(state.get("user_text") or ""),
                    "history": compact_json(state.get("history") or []),
                    "language_style": str(state.get("language_style") or ""),
                    "reply_language": str(state.get("reply_language") or ""),
                    "allowed_intents": compact_json(allowed_intents(settings.intent_config)),
                },
            ),
        },
    ]
    try:
        profile = await llm.complete_json(messages=messages, temperature=0.0, max_tokens=350)
        return {"intent_llm_profile": profile, "intent_route": "llm"}
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        return {
            "intent_llm_profile": {},
            "intent_route": "fallback",
            "safety_notes": f"intent LLM skipped: {exc}",
        }


def summarize(update: Dict[str, Any]) -> str:
    profile = update.get("intent_llm_profile") or {}
    return str(profile.get("intent") or "fallback")
