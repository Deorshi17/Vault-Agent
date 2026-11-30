"""Normalize the audio payload shape for HTTP responses."""

from __future__ import annotations

from typing import Any, Dict


async def normalize_audio(state: Dict[str, Any]) -> Dict[str, Any]:
    audio = state.get("audio") or {}
    if not isinstance(audio, dict):
        audio = {}
    return {
        "audio": audio,
        "tts_error": str(state.get("tts_error") or ""),
    }


def summarize(update: Dict[str, Any]) -> str:
    if update.get("audio"):
        return "audio ready"
    if update.get("tts_error"):
        return "tts error"
    return "audio skipped"
