"""Build a deterministic fallback intent before optional LLM routing."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from .intent_helpers import (
    configured_intent,
    configured_strategy,
    default_intent,
    default_strategy,
    has_question_signal,
    word_count,
)


async def build_fallback_intent(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    text = str(state.get("user_text") or "").strip()
    question_markers = settings.intent_config.get("question_markers", [])
    intent = default_intent(settings.intent_config)
    needs_clarification = False
    clarification_question = ""
    strategy = default_strategy(settings.intent_config)
    confidence = 0.52

    if not text:
        intent = configured_intent(settings.intent_config, "clarification_intent", intent)
        needs_clarification = True
        clarification_question = str(settings.prompts.get("clarification_fallback") or "").strip()
        strategy = configured_strategy(settings.intent_config, "clarification_strategy", strategy)
        confidence = 0.9
    elif word_count(text) <= 2 and not has_question_signal(text, question_markers) and not state.get("history"):
        intent = configured_intent(settings.intent_config, "clarification_intent", intent)
        needs_clarification = True
        clarification_question = str(settings.prompts.get("clarification_fallback") or "").strip()
        strategy = configured_strategy(settings.intent_config, "clarification_strategy", strategy)
        confidence = 0.58
    elif state.get("history"):
        intent = configured_intent(settings.intent_config, "follow_up_intent", intent)
        strategy = configured_strategy(settings.intent_config, "follow_up_strategy", strategy)
        confidence = 0.56

    route = "llm" if (settings.llm.configured and settings.enable_intent_llm) else "fallback"
    return {
        "intent_fallback": {
            "intent": intent,
            "confidence": confidence,
            "response_strategy": strategy,
            "needs_clarification": needs_clarification,
            "clarification_question": clarification_question,
            "safety_notes": "",
        },
        "intent_route": route,
    }


def summarize(update: Dict[str, Any]) -> str:
    fallback = update.get("intent_fallback") or {}
    suffix = "clarify" if fallback.get("needs_clarification") else "answer"
    return f"{fallback.get('intent', '')} -> {suffix}".strip()
