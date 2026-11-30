"""Load session conversation history."""

from __future__ import annotations

from typing import Any, Dict

from voice_assistant.memory import ConversationStore


async def load_history(state: Dict[str, Any], memory: ConversationStore) -> Dict[str, Any]:
    history = memory.history(str(state.get("session_id") or ""))
    return {
        "history": history,
        "context_turns": len(history),
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{update.get('context_turns', 0)} context messages"
