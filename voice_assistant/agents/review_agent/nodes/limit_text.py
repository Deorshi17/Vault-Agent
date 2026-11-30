"""Limit reviewed text for voice playback when needed."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from .review_helpers import limit_for_voice


async def limit_text(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    source = str(state.get("reviewed_text") or state.get("response_text") or "")
    final_text = limit_for_voice(source, settings.max_voice_reply_chars, bool(state.get("voice_output_requested")))
    return {
        "final_text": final_text,
        "response_text": final_text,
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('final_text') or ''))} chars final"
