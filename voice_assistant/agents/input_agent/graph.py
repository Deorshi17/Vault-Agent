"""Input agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from .nodes.derive_output_flags import derive_output_flags, summarize as summarize_flags
from .nodes.normalize_text import normalize_text, summarize as summarize_text


class InputAgent(LangGraphAgent):
    """Normalizes request text and derives graph routing flags."""

    agent_name = "input_agent"

    def __init__(self, settings: AssistantSettings):
        self.settings = settings
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["normalize_text", "derive_output_flags"],
            edges=[
                ["START", "normalize_text"],
                ["normalize_text", "derive_output_flags"],
                ["derive_output_flags", "END"],
            ],
        )
        workflow.add_node(
            "normalize_text",
            self._node("normalize_text", lambda state: normalize_text(state, self.settings), summarize_text),
        )
        workflow.add_node(
            "derive_output_flags",
            self._node(
                "derive_output_flags",
                lambda state: derive_output_flags(state, self.settings),
                summarize_flags,
            ),
        )
        workflow.add_edge(START, "normalize_text")
        workflow.add_edge("normalize_text", "derive_output_flags")
        workflow.add_edge("derive_output_flags", END)
        return workflow
