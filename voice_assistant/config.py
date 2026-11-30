"""Environment and resource-driven settings for the voice assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from voice_assistant.resource_loader import assistant_config, prompts_config


TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


def configured_server_port() -> int:
    config = assistant_config()
    server = config["server"]
    return _int_env(server["port_env"], int(server["default_port"]))


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float
    temperature: float
    max_tokens: int
    json_mode: bool

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)


@dataclass(frozen=True)
class SarvamSettings:
    api_key: str
    base_url: str
    stt_model: str
    stt_mode: str
    stt_language_code: str
    tts_model: str
    tts_language_code: str
    tts_speaker: str
    tts_sample_rate: int
    tts_pace: float
    timeout_seconds: float

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url)


@dataclass(frozen=True)
class AssistantSettings:
    llm: LLMSettings
    sarvam: SarvamSettings
    memory_max_turns: int
    memory_backend: str
    redis_url: str
    redis_key_prefix: str
    redis_ttl_seconds: int
    system_tone: str
    enable_language_llm: bool
    enable_intent_llm: bool
    enable_review_llm: bool
    enable_tts: bool
    max_voice_reply_chars: int
    default_language_selector: str
    language_config: Dict[str, Any]
    intent_config: Dict[str, Any]
    prompts: Dict[str, Any]

    @classmethod
    def from_env(cls) -> "AssistantSettings":
        config = assistant_config()
        llm = _llm_settings(config)
        sarvam = _sarvam_settings(config)
        assistant = config["assistant"]
        redis_url_env = str(assistant.get("redis_url_env", "REDIS_URL"))
        redis_url = os.getenv(redis_url_env, "")
        memory_backend_env = str(assistant.get("memory_backend_env", "VOICE_MEMORY_BACKEND"))
        configured_memory_backend = os.getenv(memory_backend_env)
        default_memory_backend = "redis" if redis_url else str(assistant.get("default_memory_backend", "memory"))
        review_flag = _bool_or_auto_env(
            assistant["enable_review_llm_env"],
            assistant["default_enable_review_llm"],
        )

        return cls(
            llm=llm,
            sarvam=sarvam,
            memory_max_turns=_int_env(
                assistant["memory_max_turns_env"],
                int(assistant["default_memory_max_turns"]),
            ),
            memory_backend=(configured_memory_backend or default_memory_backend).strip().lower(),
            redis_url=redis_url,
            redis_key_prefix=os.getenv(
                str(assistant.get("redis_key_prefix_env", "VOICE_REDIS_KEY_PREFIX")),
                str(assistant.get("default_redis_key_prefix", "voice_assistant:session")),
            ),
            redis_ttl_seconds=_int_env(
                str(assistant.get("redis_ttl_seconds_env", "VOICE_REDIS_TTL_SECONDS")),
                int(assistant.get("default_redis_ttl_seconds", 0)),
            ),
            system_tone=os.getenv(
                assistant["tone_env"],
                str(assistant["default_tone"]),
            ),
            enable_language_llm=_bool_env(
                assistant["enable_language_llm_env"],
                bool(assistant["default_enable_language_llm"]),
            ),
            enable_intent_llm=_bool_env(
                "VOICE_ENABLE_INTENT_LLM",
                bool(assistant.get("default_enable_intent_llm", True)),
            ),
            enable_review_llm=llm.configured if review_flag == "auto" else bool(review_flag),
            enable_tts=_bool_env(
                assistant["enable_tts_env"],
                bool(assistant["default_enable_tts"]),
            ),
            max_voice_reply_chars=_int_env(
                assistant["max_reply_chars_env"],
                int(assistant["default_max_reply_chars"]),
            ),
            default_language_selector=str(assistant["default_language_selector"]),
            language_config=config["languages"],
            intent_config=config["intents"],
            prompts=prompts_config(),
        )

    def public_status(self) -> Dict[str, object]:
        return {
            "llm_provider": self.llm.provider,
            "llm_model": self.llm.model,
            "llm_configured": self.llm.configured,
            "sarvam_configured": self.sarvam.configured,
            "stt_model": self.sarvam.stt_model,
            "stt_mode": self.sarvam.stt_mode,
            "tts_model": self.sarvam.tts_model,
            "tts_speaker": self.sarvam.tts_speaker,
            "tts_enabled": self.enable_tts,
            "language_llm_enabled": self.enable_language_llm,
            "intent_llm_enabled": self.enable_intent_llm,
            "review_llm_enabled": self.enable_review_llm,
            "memory_max_turns": self.memory_max_turns,
            "memory_backend": self.memory_backend,
            "redis_memory_configured": self.memory_backend == "redis" and bool(self.redis_url),
            "default_language_selector": self.default_language_selector,
            "language_options": public_language_options(self.language_config),
            "intent_router_enabled": self.llm.configured and self.enable_intent_llm,
            "intent_options": list(self.intent_config.get("options", [])),
        }


def public_language_options(language_config: Dict[str, Any]) -> List[Dict[str, str]]:
    options = []
    for item in language_config.get("options", []):
        options.append(
            {
                "value": str(item.get("value", "")),
                "label": str(item.get("label", item.get("value", ""))),
                "stt_mode": str(item.get("stt_mode", "")),
            }
        )
    return options


def language_option(language_config: Dict[str, Any], selector: str) -> Dict[str, Any]:
    normalized = (selector or "").strip().lower()
    first_option: Dict[str, Any] = {}
    for item in language_config.get("options", []):
        if not first_option:
            first_option = dict(item)
        value = str(item.get("value", ""))
        aliases = [str(alias) for alias in item.get("aliases", [])]
        if value.lower() == normalized or normalized in [alias.lower() for alias in aliases]:
            return dict(item)

    return first_option


def _llm_settings(config: Dict[str, Any]) -> LLMSettings:
    llm_config = config["llm"]
    provider = os.getenv(llm_config["provider_env"], str(llm_config["default_provider"])).strip().lower()
    providers = llm_config["providers"]
    default_provider = str(llm_config["default_provider"]).strip().lower()
    provider_config = providers.get(provider) or providers.get(default_provider) or _first_mapping_value(providers)
    api_key = os.getenv(
        provider_config["api_key_env"],
        os.getenv(llm_config["generic_api_key_env"], ""),
    )
    return LLMSettings(
        provider=provider,
        api_key=api_key,
        base_url=os.getenv(provider_config["base_url_env"], provider_config["default_base_url"]).rstrip("/"),
        model=os.getenv(provider_config["model_env"], provider_config["default_model"]),
        timeout_seconds=_float_env(
            llm_config["timeout_env"],
            float(llm_config["default_timeout_seconds"]),
        ),
        temperature=_float_env(
            llm_config["temperature_env"],
            float(llm_config["default_temperature"]),
        ),
        max_tokens=_int_env(llm_config["max_tokens_env"], int(llm_config["default_max_tokens"])),
        json_mode=_bool_env(llm_config["json_mode_env"], bool(llm_config["default_json_mode"])),
    )


def _sarvam_settings(config: Dict[str, Any]) -> SarvamSettings:
    sarvam_config = config["sarvam"]
    return SarvamSettings(
        api_key=_first_env(sarvam_config["api_key_envs"]),
        base_url=os.getenv(sarvam_config["base_url_env"], sarvam_config["default_base_url"]).rstrip("/"),
        stt_model=os.getenv(sarvam_config["stt_model_env"], sarvam_config["default_stt_model"]),
        stt_mode=os.getenv(sarvam_config["stt_mode_env"], sarvam_config["default_stt_mode"]),
        stt_language_code=os.getenv(
            sarvam_config["stt_language_code_env"],
            sarvam_config["default_stt_language_code"],
        ),
        tts_model=os.getenv(sarvam_config["tts_model_env"], sarvam_config["default_tts_model"]),
        tts_language_code=os.getenv(
            sarvam_config["tts_language_code_env"],
            sarvam_config["default_tts_language_code"],
        ),
        tts_speaker=os.getenv(sarvam_config["tts_speaker_env"], sarvam_config["default_tts_speaker"]),
        tts_sample_rate=_int_env(
            sarvam_config["tts_sample_rate_env"],
            int(sarvam_config["default_tts_sample_rate"]),
        ),
        tts_pace=_float_env(sarvam_config["tts_pace_env"], float(sarvam_config["default_tts_pace"])),
        timeout_seconds=_float_env(
            sarvam_config["timeout_env"],
            float(sarvam_config["default_timeout_seconds"]),
        ),
    )


def _first_env(names: List[str]) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


def _first_mapping_value(mapping: Dict[str, Any]) -> Dict[str, Any]:
    for value in mapping.values():
        return value
    raise ValueError("At least one LLM provider must be configured.")


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    clean = value.strip().lower()
    if clean in TRUE_VALUES:
        return True
    if clean in FALSE_VALUES:
        return False
    return default


def _bool_or_auto_env(name: str, default: Union[bool, str]) -> Union[bool, str]:
    value = os.getenv(name)
    if value is None:
        return default
    clean = value.strip().lower()
    if clean == "auto":
        return "auto"
    if clean in TRUE_VALUES:
        return True
    if clean in FALSE_VALUES:
        return False
    return default


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)
