"""Normalize user input text and language selector."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings


async def normalize_text(state: Dict[str, Any], settings: AssistantSettings) -> Dict[str, Any]:
    text = str(state.get("user_text") or "").strip()
    requested_language = str(
        state.get("requested_language") or settings.default_language_selector
    ).strip()
    return {
        "user_text": text,
        "requested_language": requested_language,
        "normalized_input_ready": bool(text),
    }


def summarize(update: Dict[str, Any]) -> str:
    return "ready" if update.get("normalized_input_ready") else "empty"
