"""Config-driven language profile helpers."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def profile_from_option(language_config: Dict[str, Any], selector: str) -> Dict[str, Any]:
    normalized = clean_text(selector).lower()
    first_option: Dict[str, Any] = {}
    for item in language_config.get("options", []):
        option = dict(item)
        if not first_option:
            first_option = option
        aliases = [str(alias).lower() for alias in option.get("aliases", [])]
        value = str(option.get("value", "")).lower()
        if normalized == value or normalized in aliases:
            return option
    return first_option


def profile_by_style(language_config: Dict[str, Any], style: str) -> Dict[str, Any]:
    normalized = clean_text(style).lower()
    for item in language_config.get("options", []):
        option = dict(item)
        if clean_text(option.get("style")).lower() == normalized:
            return option
    return profile_from_option(language_config, "")


def profile_from_stt(language_config: Dict[str, Any], language_code: str) -> Dict[str, Any]:
    normalized = clean_text(language_code).lower()
    for item in language_config.get("options", []):
        option = dict(item)
        if clean_text(option.get("stt_language_code")).lower() == normalized:
            return option
    return profile_from_option(language_config, "")


def profile_payload(
    option: Dict[str, Any],
    confidence: float,
    notes: str,
) -> Dict[str, Any]:
    return {
        "language_code": str(option.get("stt_language_code") or option.get("value") or ""),
        "style": str(option.get("style") or ""),
        "reply_language": str(option.get("reply_language") or option.get("label") or ""),
        "tts_language_code": str(option.get("tts_language_code") or ""),
        "confidence": confidence,
        "notes": notes,
    }


def valid_styles(language_config: Dict[str, Any]) -> List[str]:
    return [str(item) for item in language_config.get("styles", [])]


def valid_language_codes(language_config: Dict[str, Any]) -> List[str]:
    return [str(item) for item in language_config.get("valid_language_codes", [])]


def valid_tts_language_codes(language_config: Dict[str, Any]) -> List[str]:
    codes = []
    for item in language_config.get("options", []):
        code = str(item.get("tts_language_code") or "")
        if code and code not in codes:
            codes.append(code)
    return codes


def first_configured_profile(language_config: Dict[str, Any]) -> Dict[str, Any]:
    option = profile_from_option(language_config, "")
    return profile_payload(option, 0.5, "configured default")


def clean_from_allowed(value: Any, allowed: Iterable[str], default: str) -> str:
    normalized = clean_text(value)
    for item in allowed:
        if normalized.lower() == str(item).lower():
            return str(item)
    return default


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def has_any_char_in_named_range(
    text: str,
    language_config: Dict[str, Any],
    range_name: str,
) -> bool:
    range_values = language_config.get("script_ranges", {}).get(range_name, [])
    if len(range_values) < 2:
        return False
    start = int(range_values[0])
    end = int(range_values[1])
    for char in text:
        if start <= ord(char) <= end:
            return True
    return False


def contains_configured_word(text: str, words: Iterable[str]) -> bool:
    configured = {clean_text(word).lower() for word in words if clean_text(word)}
    if not configured:
        return False
    for token in word_tokens(text):
        if token.lower() in configured:
            return True
    return False


def word_tokens(text: str) -> List[str]:
    tokens: List[str] = []
    current: List[str] = []
    for char in text:
        if char.isalpha():
            current.append(char)
            continue
        if current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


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
