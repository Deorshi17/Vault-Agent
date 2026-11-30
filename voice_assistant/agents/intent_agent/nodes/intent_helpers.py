"""Config-driven intent helper functions."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def allowed_intents(intent_config: Dict[str, Any]) -> List[str]:
    return [str(item) for item in intent_config.get("options", [])]


def default_intent(intent_config: Dict[str, Any]) -> str:
    configured = str(intent_config.get("default_intent") or "").strip()
    options = allowed_intents(intent_config)
    if configured in options:
        return configured
    if options:
        return options[0]
    return ""


def default_strategy(intent_config: Dict[str, Any]) -> str:
    return str(intent_config.get("default_response_strategy") or "")


def configured_intent(intent_config: Dict[str, Any], key: str, fallback: str) -> str:
    configured = str(intent_config.get(key) or "").strip()
    options = allowed_intents(intent_config)
    if configured in options:
        return configured
    if fallback in options:
        return fallback
    return default_intent(intent_config)


def configured_strategy(intent_config: Dict[str, Any], key: str, fallback: str) -> str:
    return str(intent_config.get(key) or fallback or default_strategy(intent_config))


def clean_from_allowed(value: Any, allowed: Iterable[str], default: str) -> str:
    normalized = str(value or "").strip().lower()
    for item in allowed:
        if normalized == str(item).lower():
            return str(item)
    return default


def bounded_confidence(value: Any, default: float) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return default
    if confidence < 0:
        return 0.0
    if confidence > 1:
        return 1.0
    return confidence


def bool_value(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def word_count(text: str) -> int:
    count = 0
    in_word = False
    for char in text:
        if char.isalnum():
            if not in_word:
                count += 1
            in_word = True
            continue
        in_word = False
    return count


def has_question_signal(text: str, markers: Iterable[str]) -> bool:
    lowered = text.lower()
    for marker in markers:
        normalized = str(marker or "").strip().lower()
        if normalized and normalized in lowered:
            return True
    return False
