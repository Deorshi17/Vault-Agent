"""Validate the LLM intent payload against configured options."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.config import AssistantSettings
from .intent_helpers import (
    allowed_intents,
    bool_value,
    bounded_confidence,
    clean_from_allowed,
    default_intent,
    default_strategy,
)


async def normalize_intent(
    state: Dict[str, Any],
    settings: AssistantSettings,
) -> Dict[str, Any]:
    fallback = dict(state.get("intent_fallback") or {})
    profile = dict(state.get("intent_llm_profile") or {})
    intent = clean_from_allowed(
        profile.get("intent"),
        allowed_intents(settings.intent_config),
        str(fallback.get("intent") or default_intent(settings.intent_config)),
    )
    needs_clarification = bool_value(
        profile.get("needs_clarification"),
        bool(fallback.get("needs_clarification")),
    )
    question = str(profile.get("clarification_question") or fallback.get("clarification_question") or "").strip()
    if needs_clarification and not question:
        question = str(settings.prompts.get("clarification_fallback") or "").strip()
    return {
        "intent": intent,
        "intent_confidence": bounded_confidence(profile.get("confidence"), float(fallback.get("confidence") or 0.5)),
        "response_strategy": str(profile.get("response_strategy") or fallback.get("response_strategy") or default_strategy(settings.intent_config)),
        "needs_clarification": needs_clarification,
        "clarification_question": question,
        "safety_notes": str(profile.get("safety_notes") or fallback.get("safety_notes") or "").strip(),
    }


def summarize(update: Dict[str, Any]) -> str:
    suffix = "clarify" if update.get("needs_clarification") else "answer"
    return f"{update.get('intent', '')} -> {suffix}".strip()
