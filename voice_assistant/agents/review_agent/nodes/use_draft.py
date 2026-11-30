"""Use the original answer when review is disabled or unavailable."""

from __future__ import annotations

from typing import Any, Dict


async def use_draft(state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "reviewed_text": str(state.get("review_source_text") or state.get("response_text") or ""),
        "review_route": "draft",
    }


def summarize(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('reviewed_text') or ''))} chars draft"
