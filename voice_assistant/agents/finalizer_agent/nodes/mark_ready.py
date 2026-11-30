"""Mark final output readiness."""

from __future__ import annotations

from typing import Any, Dict


async def mark_ready(state: Dict[str, Any]) -> Dict[str, Any]:
    return {"output_ready": bool(str(state.get("final_text") or "").strip())}


def summarize(update: Dict[str, Any]) -> str:
    return "ready" if update.get("output_ready") else "empty"
