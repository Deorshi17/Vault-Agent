"""Set the clarification response."""

from __future__ import annotations

from typing import Any, Dict


async def set_response(state: Dict[str, Any]) -> Dict[str, Any]:
    question = str(state.get("clarification_question") or "").strip()
    return {
        "response_text": question,
        "final_text": question,
        "graph_route": "clarification",
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('response_text') or ''))} chars response"
