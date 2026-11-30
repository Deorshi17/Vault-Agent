"""Derive graph routing flags for text, review, and voice output."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings


async def derive_output_flags(state: Dict[str, Any], settings: AssistantSettings) -> Dict[str, Any]:
    speak = bool(state.get("speak"))
    return {
        "speak": speak,
        "review_requested": bool(settings.enable_review_llm and settings.llm.configured),
        "voice_output_requested": bool(speak and settings.enable_tts),
    }


def summarize(update: Dict[str, Any]) -> str:
    return "voice" if update.get("voice_output_requested") else "text"
