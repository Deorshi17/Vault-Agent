"""Build LLM messages for response generation."""

from __future__ import annotations

from typing import Any, Dict, List

from voice_assistant.config import AssistantSettings
from voice_assistant.prompting import render_lines
from .message_helpers import style_instruction, trimmed_history


async def build_messages(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    prompts = settings.prompts
    style = str(state.get("language_style") or "english")
    reply_language = str(state.get("reply_language") or "English")
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": render_lines(
                prompts.get("answer_system", []),
                {
                    "tone": settings.system_tone,
                    "style_instruction": style_instruction(prompts, style, reply_language),
                    "intent": str(state.get("intent") or ""),
                    "response_strategy": str(state.get("response_strategy") or ""),
                    "safety_notes": str(state.get("safety_notes") or ""),
                },
            ),
        }
    ]
    messages.extend(trimmed_history(state.get("history") or [], settings.memory_max_turns * 2))
    messages.append({"role": "user", "content": str(state.get("user_text") or "")})
    return {"answer_messages": messages}


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(update.get('answer_messages') or [])} messages"
