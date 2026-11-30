"""Starlette routes for the voice assistant UI and API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from voice_assistant.config import AssistantSettings
from voice_assistant.providers import ProviderConfigurationError, ProviderRequestError
from voice_assistant.service import VoiceAssistantService


STATIC_DIR = Path(__file__).resolve().parent / "static"
_SERVICE: VoiceAssistantService | None = None


def voice_routes() -> list:
    return [
        Route("/voice", voice_index, methods=["GET"]),
        Route("/voice/", voice_index, methods=["GET"]),
        Route("/voice/api/config", voice_config, methods=["GET"]),
        Route("/voice/api/chat", voice_chat, methods=["POST"]),
        Route("/voice/api/voice", voice_audio, methods=["POST"]),
        Route("/voice/api/reset", voice_reset, methods=["POST"]),
        Route("/favicon.ico", favicon_empty, methods=["GET"]),
        Route("/voice/favicon.ico", favicon_empty, methods=["GET"]),
        Mount("/voice/static", app=StaticFiles(directory=str(STATIC_DIR)), name="voice-static"),
    ]


async def favicon_empty(request: Request) -> Response:
    return Response(status_code=204)


async def voice_index(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def voice_config(request: Request) -> JSONResponse:
    return JSONResponse(get_service().public_status())


async def voice_chat(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error("Invalid JSON body.", 400)

    text = str(payload.get("text") or "")
    result = await _run_provider_call(
        get_service().chat_text(
            text=text,
            session_id=_string(payload.get("session_id")),
            requested_language=_string(payload.get("language")),
            speak=bool(payload.get("speak", False)),
        )
    )
    return result


async def voice_audio(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("audio")
    if not isinstance(upload, UploadFile):
        return _error("Multipart field 'audio' is required.", 400)

    audio_bytes = await upload.read()
    result = await _run_provider_call(
        get_service().chat_audio(
            audio_bytes=audio_bytes,
            filename=upload.filename or "speech.webm",
            content_type=upload.content_type or "application/octet-stream",
            session_id=_string(form.get("session_id")),
            requested_language=_string(form.get("language")),
            stt_mode=_string(form.get("mode")),
            speak=_form_bool(form.get("speak"), True),
        )
    )
    return result


async def voice_reset(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        payload = {}
    session_id = _string(payload.get("session_id"))
    if session_id:
        get_service().reset(session_id)
    return JSONResponse({"ok": True, "session_id": session_id})


def get_service() -> VoiceAssistantService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = VoiceAssistantService(AssistantSettings.from_env())
    return _SERVICE


async def _run_provider_call(awaitable: Any) -> JSONResponse:
    try:
        result = await awaitable
        return JSONResponse(result)
    except ValueError as exc:
        return _error(str(exc), 400)
    except ProviderConfigurationError as exc:
        return _error(str(exc), 503)
    except ProviderRequestError as exc:
        return _error(str(exc), 502)


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": True, "message": message}, status_code=status_code)


def _string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _form_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
