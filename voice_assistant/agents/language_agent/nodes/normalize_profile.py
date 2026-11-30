"""Validate the LLM language profile against configured options."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from .profile_helpers import (
    bounded_confidence,
    clean_from_allowed,
    first_configured_profile,
    profile_by_style,
    valid_language_codes,
    valid_styles,
    valid_tts_language_codes,
)


async def normalize_profile(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    fallback = dict(state.get("language_fallback") or {})
    default_profile = first_configured_profile(settings.language_config)
    profile = dict(state.get("language_llm_profile") or {})
    configured_styles = valid_styles(settings.language_config)
    fallback_style = str(fallback.get("style") or default_profile.get("style") or "")
    style = clean_from_allowed(profile.get("style"), configured_styles, fallback_style)
    style_option = profile_by_style(settings.language_config, style)

    language_code = clean_from_allowed(
        profile.get("language_code"),
        valid_language_codes(settings.language_config),
        str(fallback.get("language_code") or style_option.get("stt_language_code") or default_profile.get("language_code") or ""),
    )
    tts_language_code = clean_from_allowed(
        profile.get("tts_language_code"),
        valid_tts_language_codes(settings.language_config),
        str(fallback.get("tts_language_code") or style_option.get("tts_language_code") or default_profile.get("tts_language_code") or ""),
    )
    reply_language = str(
        profile.get("reply_language")
        or fallback.get("reply_language")
        or style_option.get("reply_language")
        or default_profile.get("reply_language")
        or ""
    ).strip()
    notes = str(profile.get("notes") or fallback.get("notes") or "normalized").strip()
    return {
        "detected_language": language_code,
        "language_style": style,
        "reply_language": reply_language,
        "tts_language_code": tts_language_code,
        "language_confidence": bounded_confidence(profile.get("confidence"), float(fallback.get("confidence") or 0.5)),
        "language_notes": notes,
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{update.get('language_style', '')} -> {update.get('tts_language_code', '')}".strip()
