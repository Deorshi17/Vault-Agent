"""Apply the fallback intent profile directly."""

from __future__ import annotations

from typing import Any, Dict


async def apply_fallback(state: Dict[str, Any]) -> Dict[str, Any]:
    fallback = dict(state.get("intent_fallback") or {})
    return {
        "intent": str(fallback.get("intent") or ""),
        "intent_confidence": float(fallback.get("confidence") or 0.5),
        "response_strategy": str(fallback.get("response_strategy") or ""),
        "needs_clarification": bool(fallback.get("needs_clarification")),
        "clarification_question": str(fallback.get("clarification_question") or ""),
        "safety_notes": str(fallback.get("safety_notes") or ""),
    }


def summarize(update: Dict[str, Any]) -> str:
    suffix = "clarify" if update.get("needs_clarification") else "answer"
    return f"{update.get('intent', '')} -> {suffix}".strip()
