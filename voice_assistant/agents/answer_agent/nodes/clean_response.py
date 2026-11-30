"""Normalize the generated response text."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings


async def clean_response(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    text = str(state.get("draft_response_text") or "").strip()
    if not text:
        text = str(settings.prompts.get("empty_answer_response") or "").strip()
    return {
        "response_text": text,
        "graph_route": "answer",
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('response_text') or ''))} chars response"
