"""End-to-end flow checks for the standalone voice assistant.

The checks use mocked provider responses so they can run without real API keys
or paid network calls.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List

from starlette.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import create_app
from voice_assistant import app as app_module
from voice_assistant.config import AssistantSettings
from voice_assistant.memory import create_conversation_store
from voice_assistant.resource_loader import prompts_config
from voice_assistant.service import VoiceAssistantService, is_voice_stop_command


LLM_KEYS = ["GROQ_API_KEY", "GEMINI_API_KEY", "VOICE_LLM_API_KEY"]
SARVAM_KEYS = ["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"]
MEMORY_KEYS = ["VOICE_MEMORY_BACKEND", "REDIS_URL", "VOICE_REDIS_KEY_PREFIX", "VOICE_REDIS_TTL_SECONDS"]


@contextmanager
def temporary_env(values: Dict[str, str], unset: Iterable[str] = ()):
    original = {}
    keys = set(values)
    keys.update(unset)
    for key in keys:
        original[key] = os.environ.get(key)
    try:
        for key in unset:
            os.environ.pop(key, None)
        for key, value in values.items():
            os.environ[key] = value
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def trace_has(result: Dict[str, Any], agent_name: str) -> bool:
    for item in result.get("trace") or []:
        if item.get("agent") == agent_name:
            return True
    return False


def make_service_with_fake_llm(review_enabled: str = "auto", sarvam_configured: bool = False) -> VoiceAssistantService:
    values = {
        "GROQ_API_KEY": "test-key",
        "VOICE_ENABLE_LANGUAGE_LLM": "true",
        "VOICE_ENABLE_INTENT_LLM": "true",
        "VOICE_ENABLE_REVIEW_LLM": review_enabled,
        "VOICE_ENABLE_TTS": "true",
    }
    if sarvam_configured:
        values["SARVAM_API_KEY"] = "test-key"
    with temporary_env(
        values,
        unset=["GEMINI_API_KEY", "VOICE_LLM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY", *MEMORY_KEYS],
    ):
        service = VoiceAssistantService(AssistantSettings.from_env())

    async def fake_post(payload: Dict[str, Any]) -> Dict[str, Any]:
        system = payload["messages"][0]["content"]
        user = payload["messages"][-1]["content"]
        if "language routing agent" in system:
            return chat_response(
                '{"language_code":"hi-IN","style":"hinglish","reply_language":"Hinglish",'
                '"tts_language_code":"hi-IN","confidence":0.93,"notes":"mock"}'
            )
        if "intent routing specialist" in system:
            if "Ambiguous" in user:
                return chat_response(
                    '{"intent":"clarification","confidence":0.91,'
                    '"response_strategy":"ask_one_specific_follow_up",'
                    '"needs_clarification":true,'
                    '"clarification_question":"Which topic should I explain?",'
                    '"safety_notes":""}'
                )
            return chat_response(
                '{"intent":"qa","confidence":0.96,'
                '"response_strategy":"answer_directly_with_context",'
                '"needs_clarification":false,'
                '"clarification_question":"",'
                '"safety_notes":""}'
            )
        if "strict response reviewer" in system:
            return chat_response("Reviewed answer.")
        return chat_response("Draft answer.")

    service.llm._post_chat = fake_post
    return service


def chat_response(content: str) -> Dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


async def check_blueprint() -> None:
    with temporary_env({}, unset=[*LLM_KEYS, *SARVAM_KEYS, *MEMORY_KEYS]):
        service = VoiceAssistantService(AssistantSettings.from_env())
    blueprint = service.public_status()["langgraph"]
    expected_agents = {
        "input_agent",
        "language_agent",
        "context_agent",
        "intent_agent",
        "answer_agent",
        "clarification_agent",
        "review_agent",
        "finalizer_agent",
        "speech_agent",
        "memory_agent",
    }
    assert_true(set(blueprint["agent_graphs"]) == expected_agents, "all agent subgraphs should be exposed")
    assert_true(len(blueprint["nodes"]) == 10, "top graph should expose 10 agents")
    assert_true(
        sum(len(graph["nodes"]) for graph in blueprint["agent_graphs"].values()) == 31,
        "nested graphs should expose 31 internal nodes",
    )


async def check_prompt_text_files() -> None:
    prompts = prompts_config()
    prompt_dir = PROJECT_ROOT / "prompts"
    assert_true(prompt_dir.is_dir(), "top-level prompts directory should exist")
    assert_true(
        "Keep it fast" in "\n".join(prompts["language_router_system"]),
        "language router prompt should load from text files",
    )
    assert_true(
        "short spoken sentences" in "\n".join(prompts["answer_system"]),
        "answer prompt should load from text files",
    )


async def check_memory_store() -> None:
    store = create_conversation_store(max_turns=4)
    session_id = store.ensure_session("")
    store.add_turn(session_id, "What is UPI?", "UPI is a payments system.")
    store.add_turn(session_id, "Who runs it?", "NPCI runs it.")
    history = store.history(session_id)
    assert_true(len(history) == 4, "memory store should retain recent context messages")
    assert_true(history[-1]["content"] == "NPCI runs it.", "memory should preserve answer context")
    store.reset(session_id)
    assert_true(store.history(session_id) == [], "memory reset should clear session")


async def check_no_key_fallback() -> None:
    with temporary_env({}, unset=[*LLM_KEYS, *SARVAM_KEYS, *MEMORY_KEYS]):
        service = VoiceAssistantService(AssistantSettings.from_env())
        result = await service.chat_text("kya tum UPI explain kar sakte ho?", requested_language="auto", speak=True)
    assert_true("LLM is not configured" in result["message"]["content"], "missing LLM key should return clear text")
    assert_true(result["language"]["style"] == "hinglish", "Hinglish fallback should detect configured terms")
    assert_true(trace_has(result, "language_agent.apply_fallback"), "language fallback node should run")
    assert_true(trace_has(result, "speech_agent.skip_audio"), "speech skip node should run without Sarvam key")


async def check_llm_answer_review() -> None:
    service = make_service_with_fake_llm(review_enabled="auto")
    result = await service.chat_text("What is UPI?", requested_language="auto", speak=False)
    assert_true(result["message"]["content"] == "Reviewed answer.", "reviewed answer should be final")
    assert_true(trace_has(result, "language_agent.llm_profile"), "language LLM node should run")
    assert_true(trace_has(result, "intent_agent.llm_intent"), "intent LLM node should run")
    assert_true(trace_has(result, "answer_agent.call_llm"), "answer LLM node should run")
    assert_true(trace_has(result, "review_agent.llm_review"), "review node should run")
    assert_true(len(service.memory.history(result["session_id"])) == 2, "turn should be committed to memory")


async def check_clarification_route() -> None:
    service = make_service_with_fake_llm(review_enabled="auto")
    result = await service.chat_text("Ambiguous", requested_language="auto", speak=False)
    assert_true(result["message"]["content"] == "Which topic should I explain?", "clarification text should be final")
    assert_true(trace_has(result, "clarification_agent.choose_question"), "clarification agent should run")
    assert_true(not trace_has(result, "answer_agent.call_llm"), "answer agent should be skipped on clarification")


async def check_review_disabled_route() -> None:
    service = make_service_with_fake_llm(review_enabled="false")
    result = await service.chat_text("Explain IMPS.", requested_language="auto", speak=False)
    assert_true(result["message"]["content"] == "Draft answer.", "draft should be final when review is disabled")
    assert_true(not trace_has(result, "review_agent.llm_review"), "review agent should not run when disabled")


async def check_tts_route() -> None:
    service = make_service_with_fake_llm(review_enabled="false", sarvam_configured=True)

    async def fake_synthesize(text: str, language_code: str = "", speaker: str = "") -> Dict[str, Any]:
        return {
            "audio_base64": base64.b64encode(b"audio").decode("ascii"),
            "mime_type": "audio/wav",
            "request_id": "mock-tts",
            "language_code": language_code,
            "speaker": speaker or "shubh",
        }

    service.speech.synthesize = fake_synthesize
    result = await service.chat_text("Bol ke batao UPI kya hai.", requested_language="hinglish", speak=True)
    assert_true(bool(result["audio"]), "audio payload should be returned when TTS is configured")
    assert_true(trace_has(result, "speech_agent.synthesize_audio"), "speech synthesis node should run")


async def check_audio_stt_route() -> None:
    service = make_service_with_fake_llm(review_enabled="false")

    async def fake_transcribe(
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        language_code: str = "",
        mode: str = "",
    ) -> Dict[str, Any]:
        assert_true(audio_bytes == b"fake-audio", "audio bytes should reach STT provider")
        assert_true(mode == "codemix", "auto language should use codemix STT mode")
        return {
            "transcript": "UPI kya hota hai?",
            "language_code": "hi-IN",
            "language_probability": 0.88,
            "request_id": "mock-stt",
            "raw": {},
        }

    service.speech.transcribe = fake_transcribe
    result = await service.chat_audio(
        audio_bytes=b"fake-audio",
        filename="speech.webm",
        content_type="audio/webm",
        requested_language="auto",
        speak=False,
    )
    assert_true(result["transcript"]["transcript"] == "UPI kya hota hai?", "STT transcript should be returned")
    assert_true(trace_has(result, "answer_agent.call_llm"), "audio transcript should continue to answer agent")


async def check_voice_stop_command() -> None:
    service = make_service_with_fake_llm(review_enabled="false")

    async def fake_transcribe(
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        language_code: str = "",
        mode: str = "",
    ) -> Dict[str, Any]:
        return {
            "transcript": "stop voice assistant",
            "language_code": "en-IN",
            "language_probability": 0.99,
            "request_id": "mock-stop",
            "raw": {},
        }

    service.speech.transcribe = fake_transcribe
    result = await service.chat_audio(
        audio_bytes=b"fake-audio",
        filename="speech.webm",
        content_type="audio/webm",
        requested_language="auto",
        speak=True,
    )
    assert_true(is_voice_stop_command("please stop voice assistant"), "stop phrase helper should match")
    assert_true(result["control"]["action"] == "stop_voice_mode", "voice stop command should return stop control")
    assert_true(result["audio"] is None, "voice stop command should skip TTS")
    assert_true(not trace_has(result, "answer_agent.call_llm"), "voice stop command should skip answer LLM")


def check_http_routes() -> None:
    app_module._SERVICE = None
    with temporary_env({}, unset=[*LLM_KEYS, *SARVAM_KEYS, *MEMORY_KEYS]):
        client = TestClient(create_app())
        health = client.get("/health")
        index = client.get("/voice")
        static_js = client.get("/voice/static/app.js")
        static_css = client.get("/voice/static/styles.css")
        config = client.get("/voice/api/config")
        empty_chat = client.post("/voice/api/chat", json={"text": ""})
        invalid_chat = client.post("/voice/api/chat", content="not-json")
        missing_audio = client.post("/voice/api/voice", data={})
        reset = client.post("/voice/api/reset", json={"session_id": "test-session"})
    assert_true(health.status_code == 200, "health route should respond")
    assert_true(index.status_code == 200 and "Indian Voice Assistant" in index.text, "UI index should load")
    assert_true("app.js?v=mode-routing-8" in index.text, "UI should cache-bust mode-routing JavaScript")
    assert_true("Speak reply" not in index.text, "UI should not offer a global speak toggle")
    assert_true("styles.css?v=fit-4" in index.text, "UI should cache-bust fitted CSS")
    assert_true(static_js.status_code == 200 and "graphSummary" in static_js.text, "UI JavaScript should load")
    assert_true(static_css.status_code == 200 and "height: 100dvh" in static_css.text, "UI shell should fit viewport")
    assert_true("body" in static_css.text and "overflow: hidden" in static_css.text, "page scroll should stay contained")
    assert_true("submitTypedMessage" in static_js.text, "UI should submit textarea on Enter")
    assert_true("NumpadEnter" in static_js.text, "UI should support keyboard Enter variants")
    assert_true("startVoiceActivityMonitor" in static_js.text, "UI should auto-submit recordings after silence")
    assert_true("startVoiceMode" in static_js.text, "UI should provide hands-free voice mode")
    assert_true("scheduleNextListening" in static_js.text, "UI should listen again after a voice response")
    assert_true("stopAssistantSpeech" in static_js.text, "UI should stop previous assistant audio on interruption")
    assert_true("Interrupt assistant and listen" in static_js.text, "UI should expose barge-in voice control")
    assert_true("isVoiceStopCommand" in static_js.text, "UI should handle typed voice stop command")
    assert_true("stop_voice_mode" in static_js.text, "UI should handle voice stop control responses")
    assert_true("startStopCommandListener" in static_js.text, "UI should listen for stop command during speech")
    assert_true("webkitSpeechRecognition" in static_js.text, "UI should use browser speech recognition for stop hotword")
    assert_true("speak: false" in static_js.text, "typed chat should request text-only responses")
    assert_true('form.append("speak", "true")' in static_js.text, "voice chat should request spoken responses")
    assert_true(config.json()["memory_backend"] == "memory", "default memory backend should be in-process")
    assert_true(config.status_code == 200 and config.json()["langgraph"]["agent_graphs"], "config should expose graphs")
    assert_true(empty_chat.status_code == 400, "empty text should be rejected")
    assert_true(invalid_chat.status_code == 400, "invalid JSON should be rejected")
    assert_true(missing_audio.status_code == 400, "missing audio upload should be rejected")
    assert_true(reset.status_code == 200 and reset.json()["ok"], "reset should respond")


async def main() -> None:
    checks = [
        ("LangGraph blueprint", check_blueprint),
        ("Prompt text files", check_prompt_text_files),
        ("Memory store", check_memory_store),
        ("No-key text fallback", check_no_key_fallback),
        ("Mock LLM answer + review", check_llm_answer_review),
        ("Clarification route", check_clarification_route),
        ("Review disabled route", check_review_disabled_route),
        ("Mock TTS route", check_tts_route),
        ("Mock audio STT route", check_audio_stt_route),
        ("Voice stop command", check_voice_stop_command),
    ]
    for name, check in checks:
        await check()
        print(f"PASS {name}")
    check_http_routes()
    print("PASS HTTP routes")


if __name__ == "__main__":
    asyncio.run(main())
