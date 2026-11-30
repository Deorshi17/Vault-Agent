"""Prompt message helpers for answer generation."""

from __future__ import annotations

from typing import Any, Dict, List


def trimmed_history(history: List[Dict[str, str]], max_items: int) -> List[Dict[str, str]]:
    if max_items <= 0:
        return []
    messages = []
    for item in history[-max_items:]:
        role = str(item.get("role") or "").strip()
        content = str(item.get("content") or "").strip()
        if role and content:
            messages.append({"role": role, "content": content})
    return messages


def style_instruction(prompts: Dict[str, Any], style: str, reply_language: str) -> str:
    instructions = prompts.get("style_instructions") or {}
    configured = instructions.get(style)
    if configured:
        return str(configured)
    fallback = str(prompts.get("fallback_style_instruction") or "Reply in {reply_language}.")
    return fallback.format(reply_language=reply_language or "English")
