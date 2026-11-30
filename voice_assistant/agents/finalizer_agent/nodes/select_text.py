"""Select the best available output text."""

from __future__ import annotations

from typing import Any, Dict


async def select_text(state: Dict[str, Any]) -> Dict[str, Any]:
    return {"final_text": str(state.get("final_text") or state.get("response_text") or "")}


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('final_text') or ''))} chars"
