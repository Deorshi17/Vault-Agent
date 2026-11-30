"""Ask the LLM to route English, Hindi, or Hinglish language style."""

from __future__ import annotations

from typing import Any, Dict, List

from voice_assistant.config import AssistantSettings, public_language_options
from voice_assistant.prompting import compact_json, render_lines
from voice_assistant.providers import LLMClient
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError
from .profile_helpers import valid_language_codes, valid_styles


async def llm_profile(
    state: Dict[str, Any],
    settings: AssistantSettings,
    llm: LLMClient,
) -> Dict[str, Any]:
    prompts = settings.prompts
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": render_lines(prompts.get("language_router_system", []), {}),
        },
        {
            "role": "user",
            "content": render_lines(
                prompts.get("language_router_user", []),
                {
                    "user_text": str(state.get("user_text") or ""),
                    "requested_language": str(state.get("requested_language") or ""),
                    "stt_language_code": str(state.get("stt_language_code") or ""),
                    "valid_language_codes": compact_json(valid_language_codes(settings.language_config)),
                    "valid_styles": compact_json(valid_styles(settings.language_config)),
                    "language_options": compact_json(public_language_options(settings.language_config)),
                },
            ),
        },
    ]
    try:
        profile = await llm.complete_json(messages=messages, temperature=0.0, max_tokens=300)
        return {"language_llm_profile": profile, "language_route": "llm"}
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        return {
            "language_llm_profile": {},
            "language_route": "fallback",
            "language_notes": f"language LLM skipped: {exc}",
        }


def summarize(update: Dict[str, Any]) -> str:
    profile = update.get("language_llm_profile") or {}
    style = profile.get("style") or "fallback"
    return f"{style} profile"
