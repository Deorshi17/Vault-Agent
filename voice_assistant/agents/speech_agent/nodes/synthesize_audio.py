"""Synthesize audio with the configured Sarvam client."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.providers import SarvamSpeechClient
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError


async def synthesize_audio(
    state: Dict[str, Any],
    speech: SarvamSpeechClient,
) -> Dict[str, Any]:
    try:
        audio = await speech.synthesize(
            text=str(state.get("final_text") or ""),
            language_code=str(state.get("tts_language_code") or ""),
        )
        return {"audio": audio, "tts_error": ""}
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        return {"audio": {}, "tts_error": str(exc), "speech_route": "skip"}


def summarize(update: Dict[str, Any]) -> str:
    if update.get("audio"):
        return "audio ready"
    return "audio unavailable"
