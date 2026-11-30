"""Resolve or create a session before writing memory."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.memory import ConversationStore


async def resolve_session(state: Dict[str, Any], memory: ConversationStore) -> Dict[str, Any]:
    session_id = memory.ensure_session(state.get("session_id"))
    return {"session_id": session_id}


def summarize(update: Dict[str, Any]) -> str:
    return "session ready" if update.get("session_id") else "session missing"
