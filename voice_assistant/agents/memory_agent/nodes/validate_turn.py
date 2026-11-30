"""Validate that a turn is ready to commit to memory."""

from __future__ import annotations

from typing import Any, Dict


async def validate_turn(state: Dict[str, Any]) -> Dict[str, Any]:
    user_text = str(state.get("user_text") or "").strip()
    final_text = str(state.get("final_text") or "").strip()
    return {"memory_ready": bool(user_text and final_text)}


def summarize(update: Dict[str, Any]) -> str:
    return "ready" if update.get("memory_ready") else "not ready"
