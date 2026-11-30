"""Apply the fallback language profile directly."""

from __future__ import annotations

from typing import Any, Dict


async def apply_fallback(state: Dict[str, Any]) -> Dict[str, Any]:
    fallback = dict(state.get("language_fallback") or {})
    return {
        "detected_language": str(fallback.get("language_code") or ""),
        "language_style": str(fallback.get("style") or ""),
        "reply_language": str(fallback.get("reply_language") or ""),
        "tts_language_code": str(fallback.get("tts_language_code") or ""),
        "language_confidence": float(fallback.get("confidence") or 0.5),
        "language_notes": str(fallback.get("notes") or "fallback"),
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{update.get('language_style', '')} fallback".strip()
