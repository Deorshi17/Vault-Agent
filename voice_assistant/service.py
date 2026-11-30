"""High-level voice assistant service used by HTTP routes."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

from voice_assistant.agents import (
    AnswerAgent,
    ClarificationAgent,
    ContextAgent,
    FinalizerAgent,
    InputAgent,
    IntentAgent,
    LanguageAgent,
    MemoryAgent,
    ReviewAgent,
    SpeechAgent,
)
from voice_assistant.config import AssistantSettings, language_option
from voice_assistant.graph import VoiceAssistantGraph
from voice_assistant.memory import create_conversation_store
from voice_assistant.providers import LLMClient, SarvamSpeechClient


class VoiceAssistantService:
    """Coordinates STT, LangGraph reasoning, TTS, and memory."""

    def __init__(self, settings: AssistantSettings):
        self.settings = settings
        self.memory = create_conversation_store(
            max_turns=settings.memory_max_turns,
            backend=settings.memory_backend,
            redis_url=settings.redis_url,
            redis_key_prefix=settings.redis_key_prefix,
            redis_ttl_seconds=settings.redis_ttl_seconds,
        )
        self.llm = LLMClient(settings.llm)
        self.speech = SarvamSpeechClient(settings.sarvam)
        self.graph = VoiceAssistantGraph(
            input_agent=InputAgent(settings),
            language_agent=LanguageAgent(settings, self.llm),
            context_agent=ContextAgent(self.memory),
            intent_agent=IntentAgent(settings, self.llm),
            answer_agent=AnswerAgent(settings, self.llm),
            clarification_agent=ClarificationAgent(settings),
            review_agent=ReviewAgent(settings, self.llm),
            finalizer_agent=FinalizerAgent(),
            speech_agent=SpeechAgent(settings, self.speech),
            memory_agent=MemoryAgent(self.memory),
        )

    async def chat_text(
        self,
        text: str,
        session_id: Optional[str] = None,
        requested_language: Optional[str] = None,
        speak: bool = False,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Text message is required.")
        sid = self.memory.ensure_session(session_id)
        final_state = await self.graph.ainvoke(
            {
                "session_id": sid,
                "user_text": clean_text,
                "requested_language": requested_language or self.settings.default_language_selector,
                "speak": speak,
                "trace": [],
                "timings_ms": {},
            }
        )
        return self._response(final_state, started, transcript=None)

    async def chat_audio(
        self,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        session_id: Optional[str] = None,
        requested_language: Optional[str] = None,
        stt_mode: Optional[str] = None,
        speak: bool = True,
    ) -> Dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Audio payload is required.")
        started = time.perf_counter()
        sid = self.memory.ensure_session(session_id)
        language_code, mode = self._stt_options(requested_language, stt_mode)
        stt_result = await self.speech.transcribe(
            audio_bytes=audio_bytes,
            filename=filename,
            content_type=content_type,
            language_code=language_code,
            mode=mode,
        )
        transcript = stt_result.get("transcript", "")
        if not transcript:
            raise ValueError("Speech could not be transcribed. Please try again.")
        if is_voice_stop_command(transcript):
            return self._voice_control_response(
                session_id=sid,
                started=started,
                transcript=stt_result,
                message="Voice assistant stopped.",
            )

        final_state = await self.graph.ainvoke(
            {
                "session_id": sid,
                "user_text": transcript,
                "requested_language": requested_language or self.settings.default_language_selector,
                "stt_language_code": stt_result.get("language_code") or "",
                "speak": speak,
                "trace": [
                    {
                        "agent": "speech_to_text",
                        "status": "ok",
                        "duration_ms": None,
                        "summary": stt_result.get("language_code") or "transcribed",
                    }
                ],
                "timings_ms": {},
            }
        )
        return self._response(final_state, started, transcript=stt_result)

    def reset(self, session_id: str) -> None:
        self.memory.reset(session_id)

    def public_status(self) -> Dict[str, object]:
        status = self.settings.public_status()
        status["langgraph"] = self.graph.blueprint()
        return status

    def _response(
        self,
        state: Dict[str, Any],
        started: float,
        transcript: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        audio = state.get("audio") or None
        return {
            "session_id": state.get("session_id"),
            "transcript": transcript,
            "message": {
                "role": "assistant",
                "content": state.get("final_text") or state.get("response_text") or "",
            },
            "language": {
                "detected_language": state.get("detected_language"),
                "style": state.get("language_style"),
                "reply_language": state.get("reply_language"),
                "tts_language_code": state.get("tts_language_code"),
                "confidence": state.get("language_confidence"),
                "notes": state.get("language_notes"),
            },
            "intent": {
                "name": state.get("intent"),
                "confidence": state.get("intent_confidence"),
                "strategy": state.get("response_strategy"),
                "needs_clarification": state.get("needs_clarification"),
                "safety_notes": state.get("safety_notes"),
            },
            "audio": audio,
            "tts_error": state.get("tts_error"),
            "trace": state.get("trace") or [],
            "timings_ms": state.get("timings_ms") or {},
            "total_ms": total_ms,
        }

    def _stt_options(
        self,
        requested_language: Optional[str],
        requested_mode: Optional[str],
    ) -> tuple:
        selector = requested_language or self.settings.default_language_selector
        option = language_option(self.settings.language_config, selector)
        language_code = str(option.get("stt_language_code") or self.settings.sarvam.stt_language_code)
        configured_mode = str(option.get("stt_mode") or self.settings.sarvam.stt_mode)
        mode = (requested_mode or configured_mode).strip()
        return language_code, mode

    def _voice_control_response(
        self,
        session_id: str,
        started: float,
        transcript: Dict[str, Any],
        message: str,
    ) -> Dict[str, Any]:
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "session_id": session_id,
            "transcript": transcript,
            "message": {"role": "assistant", "content": message},
            "language": {
                "detected_language": transcript.get("language_code"),
                "style": None,
                "reply_language": None,
                "tts_language_code": None,
                "confidence": transcript.get("language_probability"),
                "notes": "voice control command",
            },
            "intent": {
                "name": "voice_control",
                "confidence": 1,
                "strategy": "stop_voice_mode",
                "needs_clarification": False,
                "safety_notes": "",
            },
            "audio": None,
            "tts_error": None,
            "control": {"action": "stop_voice_mode", "reason": "voice_command"},
            "trace": [
                {
                    "agent": "speech_to_text",
                    "status": "ok",
                    "duration_ms": None,
                    "summary": transcript.get("language_code") or "transcribed",
                },
                {
                    "agent": "voice_control",
                    "status": "ok",
                    "duration_ms": None,
                    "summary": "stop voice mode",
                },
            ],
            "timings_ms": {},
            "total_ms": total_ms,
        }


def is_voice_stop_command(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\u0900-\u097f]+", " ", text.lower()).strip()
    compact = f" {normalized} "
    stop_phrases = {
        "stop voice assistant",
        "stop the voice assistant",
        "stop assistant",
        "stop voice",
        "voice assistant stop",
        "turn off voice assistant",
        "turn off voice mode",
        "disable voice assistant",
        "voice mode off",
        "stop listening",
        "band karo",
        "voice assistant band karo",
        "assistant band karo",
        "बस करो",
        "बंद करो",
        "वॉइस असिस्टेंट बंद करो",
        "आवाज बंद करो",
    }
    return any(f" {phrase} " in compact for phrase in stop_phrases)
