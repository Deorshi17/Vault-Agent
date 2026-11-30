"""Skip audio synthesis when voice output is disabled or unavailable."""

from __future__ import annotations

from typing import Any, Dict


async def skip_audio(state: Dict[str, Any]) -> Dict[str, Any]:
    return {"audio": {}, "tts_error": str(state.get("tts_error") or "")}


def summarize(update: Dict[str, Any]) -> str:
    return "audio skipped"
