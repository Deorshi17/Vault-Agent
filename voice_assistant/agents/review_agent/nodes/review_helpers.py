"""Helpers for review prompt construction and voice length control."""

from __future__ import annotations


def limit_for_voice(text: str, max_chars: int, voice_output_requested: bool) -> str:
    clean = str(text or "").strip()
    if not voice_output_requested or max_chars <= 0 or len(clean) <= max_chars:
        return clean

    window = clean[:max_chars].rstrip()
    boundary = last_sentence_boundary(window)
    if boundary > int(max_chars * 0.55):
        return window[: boundary + 1].strip()
    return window.strip()


def last_sentence_boundary(text: str) -> int:
    boundary = -1
    for index, char in enumerate(text):
        if char in {".", "?", "!", "।", "\n"}:
            boundary = index
    return boundary
