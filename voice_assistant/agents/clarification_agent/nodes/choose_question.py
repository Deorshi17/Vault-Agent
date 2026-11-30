"""Choose the clarification question."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings


async def choose_question(state: Dict[str, Any], settings: AssistantSettings) -> Dict[str, Any]:
    question = str(state.get("clarification_question") or "").strip()
    if not question:
        question = str(settings.prompts.get("clarification_fallback", "")).strip()
    return {"clarification_question": question}


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('clarification_question') or ''))} chars question"
