"""Build a deterministic language profile before optional LLM routing."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from .profile_helpers import (
    contains_configured_word,
    has_any_char_in_named_range,
    profile_by_style,
    profile_from_option,
    profile_from_stt,
    profile_payload,
)


async def build_fallback_profile(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    language_config = settings.language_config
    text = str(state.get("user_text") or "")
    requested = str(state.get("requested_language") or settings.default_language_selector)
    stt_code = str(state.get("stt_language_code") or "")

    option = profile_from_option(language_config, requested)
    requested_is_auto = str(option.get("value") or "").lower() == "auto"
    confidence = 0.58
    notes = "selected from requested language"

    if requested_is_auto:
        has_devanagari = has_any_char_in_named_range(text, language_config, "devanagari")
        has_latin_upper = has_any_char_in_named_range(text, language_config, "latin_upper")
        has_latin_lower = has_any_char_in_named_range(text, language_config, "latin_lower")
        has_latin = bool(has_latin_upper or has_latin_lower)
        has_hinglish_terms = contains_configured_word(text, language_config.get("hinglish_terms", []))

        if has_devanagari and has_latin:
            option = profile_by_style(language_config, language_config.get("style_for_mixed_script", "hinglish"))
            confidence = 0.74
            notes = "mixed script fallback"
        elif has_devanagari:
            option = profile_by_style(language_config, language_config.get("style_for_devanagari", "hindi"))
            confidence = 0.78
            notes = "devanagari script fallback"
        elif has_hinglish_terms:
            option = profile_by_style(language_config, language_config.get("style_for_terms", "hinglish"))
            confidence = 0.68
            notes = "configured Hinglish term fallback"
        elif stt_code:
            option = profile_from_stt(language_config, stt_code)
            confidence = 0.62
            notes = "STT language fallback"
        else:
            notes = "auto fallback"

    route = "llm" if settings.enable_language_llm and settings.llm.configured else "fallback"
    return {
        "language_fallback": profile_payload(option, confidence, notes),
        "language_route": route,
    }


def summarize(update: Dict[str, Any]) -> str:
    fallback = update.get("language_fallback") or {}
    return f"{fallback.get('style', '')} via {update.get('language_route', '')}".strip()
