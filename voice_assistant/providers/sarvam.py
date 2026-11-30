"""Sarvam speech-to-text and text-to-speech provider."""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import httpx

from voice_assistant.config import SarvamSettings
from voice_assistant.providers.llm import ProviderConfigurationError, ProviderRequestError


class SarvamSpeechClient:
    """Async REST client for Sarvam STT and TTS."""

    def __init__(self, settings: SarvamSettings):
        self.settings = settings

    def ensure_configured(self) -> None:
        if not self.settings.api_key:
            raise ProviderConfigurationError("Sarvam API key is not configured.")

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        language_code: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_configured()
        form_language = language_code or self.settings.stt_language_code
        form_mode = mode or self.settings.stt_mode
        raw_mime = (content_type or "").split(";")[0].strip().lower()
        allowed_mimes = {
            "audio/mpeg", "audio/mp3", "audio/mpeg3", "audio/x-mpeg-3", "audio/x-mp3",
            "audio/wav", "audio/x-wav", "audio/wave", "audio/pcm_s16le", "audio/l16",
            "audio/raw", "application/octet-stream", "audio/aac", "audio/x-aac",
            "audio/aiff", "audio/x-aiff", "audio/ogg", "audio/opus", "audio/flac",
            "audio/x-flac", "audio/mp4", "audio/x-m4a", "audio/amr", "audio/x-ms-wma",
            "audio/webm", "video/webm",
        }
        clean_content_type = raw_mime if raw_mime in allowed_mimes else "audio/webm"
        data = {
            "model": self.settings.stt_model,
            "mode": form_mode,
            "language_code": form_language,
        }
        files = {
            "file": (
                filename or "speech.webm",
                audio_bytes,
                clean_content_type,
            )
        }
        response = await self._post_multipart("/speech-to-text", data=data, files=files)
        transcript = str(response.get("transcript") or "").strip()
        return {
            "transcript": transcript,
            "language_code": response.get("language_code"),
            "language_probability": response.get("language_probability"),
            "request_id": response.get("request_id"),
            "raw": response,
        }

    async def synthesize(
        self,
        text: str,
        language_code: Optional[str] = None,
        speaker: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_configured()
        payload: Dict[str, Any] = {
            "text": text,
            "language_code": language_code or self.settings.tts_language_code,
            "model": self.settings.tts_model,
            "speaker": speaker or self.settings.tts_speaker,
            "pace": self.settings.tts_pace,
            "speech_sample_rate": self.settings.tts_sample_rate,
        }
        response = await self._post_json("/text-to-speech", payload)
        audios = response.get("audios") or []
        if not audios:
            raise ProviderRequestError("Sarvam TTS returned no audio.")
        combined = "".join(str(chunk) for chunk in audios)
        try:
            base64.b64decode(combined, validate=True)
        except Exception as exc:
            raise ProviderRequestError("Sarvam TTS returned invalid base64 audio.") from exc
        return {
            "audio_base64": combined,
            "mime_type": "audio/wav",
            "request_id": response.get("request_id"),
            "language_code": payload["language_code"],
            "speaker": payload["speaker"],
        }

    async def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = {
            "api-subscription-key": self.settings.api_key,
            "Content-Type": "application/json",
        }
        url = f"{self.settings.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:800] if exc.response is not None else ""
            raise ProviderRequestError(
                f"Sarvam request failed with HTTP {exc.response.status_code}: {body}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Sarvam request failed: {exc}") from exc

    async def _post_multipart(
        self,
        path: str,
        data: Dict[str, str],
        files: Dict[str, Any],
    ) -> Dict[str, Any]:
        headers = {"api-subscription-key": self.settings.api_key}
        url = f"{self.settings.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                response = await client.post(url, headers=headers, data=data, files=files)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:800] if exc.response is not None else ""
            raise ProviderRequestError(
                f"Sarvam request failed with HTTP {exc.response.status_code}: {body}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Sarvam request failed: {exc}") from exc
