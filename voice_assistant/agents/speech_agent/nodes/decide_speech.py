"""Decide whether text-to-speech should run."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings


async def decide_speech(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    final_text = str(state.get("final_text") or "").strip()
    should_speak = bool(
        state.get("voice_output_requested")
        and settings.enable_tts
        and settings.sarvam.configured
        and final_text
    )
    return {"speech_route": "synthesize" if should_speak else "skip"}


def summarize(update: Dict[str, Any]) -> str:
    return str(update.get("speech_route") or "skip")
