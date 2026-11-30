"""Typed LangGraph state and reducers for the assistant workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, TypedDict


def merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class VoiceAssistantState(TypedDict, total=False):
    session_id: str
    user_text: str
    requested_language: str
    stt_language_code: str
    speak: bool
    review_requested: bool
    voice_output_requested: bool
    detected_language: str
    language_style: str
    reply_language: str
    tts_language_code: str
    language_confidence: float
    language_notes: str
    history: List[Dict[str, str]]
    context_turns: int
    intent: str
    intent_confidence: float
    response_strategy: str
    needs_clarification: bool
    clarification_question: str
    safety_notes: str
    response_text: str
    final_text: str
    output_ready: bool
    audio: Dict[str, Any]
    tts_error: str
    memory_committed: bool
    graph_route: str
    normalized_input_ready: bool
    language_fallback: Dict[str, Any]
    language_llm_profile: Dict[str, Any]
    language_route: str
    intent_fallback: Dict[str, Any]
    intent_llm_profile: Dict[str, Any]
    intent_route: str
    answer_messages: List[Dict[str, str]]
    draft_response_text: str
    review_messages: List[Dict[str, str]]
    review_source_text: str
    review_route: str
    reviewed_text: str
    speech_route: str
    memory_ready: bool
    trace: Annotated[List[Dict[str, Any]], operator.add]
    timings_ms: Annotated[Dict[str, float], merge_dicts]
