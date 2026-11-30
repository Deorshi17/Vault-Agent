"""Prepare review prompt messages and decide if review should run."""

from __future__ import annotations

from typing import Any, Dict, List

from voice_assistant.config import AssistantSettings
from voice_assistant.prompting import render_lines


async def prepare_review(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    response_text = str(state.get("response_text") or "").strip()
    route = "review" if settings.enable_review_llm and settings.llm.configured and response_text else "draft"
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": render_lines(
                settings.prompts.get("review_system", []),
                {"style": str(state.get("language_style") or "english")},
            ),
        },
        {
            "role": "user",
            "content": render_lines(
                settings.prompts.get("review_user", []),
                {
                    "user_text": str(state.get("user_text") or ""),
                    "response_text": response_text,
                },
            ),
        },
    ]
    return {
        "review_source_text": response_text,
        "review_messages": messages,
        "review_route": route,
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{update.get('review_route', '')} route"
