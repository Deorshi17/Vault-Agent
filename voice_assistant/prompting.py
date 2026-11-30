"""Prompt rendering helpers."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable


def render_lines(lines: Iterable[str], values: Dict[str, Any]) -> str:
    rendered = []
    for line in lines:
        rendered.append(str(line).format(**values))
    return "\n".join(rendered)


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
