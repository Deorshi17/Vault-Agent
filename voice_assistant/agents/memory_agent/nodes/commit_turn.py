"""Commit a completed turn to conversation memory."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.memory import ConversationStore


async def commit_turn(state: Dict[str, Any], memory: ConversationStore) -> Dict[str, Any]:
    session_id = memory.ensure_session(state.get("session_id"))
    user_text = str(state.get("user_text") or "").strip()
    final_text = str(state.get("final_text") or "").strip()
    ready = bool(state.get("memory_ready"))
    if ready:
        memory.add_turn(session_id, user_text, final_text)
    return {"session_id": session_id, "memory_committed": ready}


def summarize(update: Dict[str, Any]) -> str:
    return "committed" if update.get("memory_committed") else "not committed"
