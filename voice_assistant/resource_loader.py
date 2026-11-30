"""Load assistant configuration resources."""

from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path
from typing import Any, Dict


RESOURCE_PACKAGE = "voice_assistant.resources"
PROJECT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

LINE_PROMPT_FILES = {
    "language_router_system": "language_router_system.txt",
    "language_router_user": "language_router_user.txt",
    "intent_router_system": "intent_router_system.txt",
    "intent_router_user": "intent_router_user.txt",
    "answer_system": "answer_system.txt",
    "review_system": "review_system.txt",
    "review_user": "review_user.txt",
}

STYLE_PROMPT_FILES = {
    "english": "style_english.txt",
    "hindi": "style_hindi.txt",
    "hinglish": "style_hinglish.txt",
}

STRING_PROMPT_FILES = {
    "fallback_style_instruction": "fallback_style_instruction.txt",
    "clarification_fallback": "clarification_fallback.txt",
    "llm_unconfigured_response": "llm_unconfigured_response.txt",
    "llm_error_response": "llm_error_response.txt",
    "empty_answer_response": "empty_answer_response.txt",
}


def load_resource(name: str) -> Dict[str, Any]:
    with resources.open_text(RESOURCE_PACKAGE, name, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Resource {name} must contain a JSON object.")
    return data


def assistant_config() -> Dict[str, Any]:
    return copy.deepcopy(load_resource("assistant_config.json"))


def prompts_config() -> Dict[str, Any]:
    config = copy.deepcopy(load_resource("prompts.json"))
    apply_text_prompts(config)
    return config


def apply_text_prompts(config: Dict[str, Any]) -> None:
    for key, filename in LINE_PROMPT_FILES.items():
        text = read_prompt_text(filename)
        if text is not None:
            config[key] = prompt_lines(text)

    style_instructions = dict(config.get("style_instructions") or {})
    for style, filename in STYLE_PROMPT_FILES.items():
        text = read_prompt_text(filename)
        if text is not None:
            style_instructions[style] = text.strip()
    config["style_instructions"] = style_instructions

    for key, filename in STRING_PROMPT_FILES.items():
        text = read_prompt_text(filename)
        if text is not None:
            config[key] = text.strip()


def read_prompt_text(filename: str) -> str | None:
    local_file = PROJECT_PROMPTS_DIR / filename
    if local_file.is_file():
        return local_file.read_text(encoding="utf-8")

    try:
        bundled_file = resources.files(RESOURCE_PACKAGE).joinpath("prompts", filename)
    except (AttributeError, ModuleNotFoundError):
        return None

    if bundled_file.is_file():
        return bundled_file.read_text(encoding="utf-8")
    return None


def prompt_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]
