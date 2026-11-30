"""Finalizer agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from .nodes.mark_ready import mark_ready, summarize as summarize_ready
from .nodes.normalize_text import normalize_text, summarize as summarize_normalized
from .nodes.select_text import select_text, summarize as summarize_selected


class FinalizerAgent(LangGraphAgent):
    """Ensures the graph has one canonical text field before output routing."""

    agent_name = "finalizer_agent"

    def __init__(self):
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["select_text", "normalize_text", "mark_ready"],
            edges=[
                ["START", "select_text"],
                ["select_text", "normalize_text"],
                ["normalize_text", "mark_ready"],
                ["mark_ready", "END"],
            ],
        )
        workflow.add_node("select_text", self._node("select_text", select_text, summarize_selected))
        workflow.add_node("normalize_text", self._node("normalize_text", normalize_text, summarize_normalized))
        workflow.add_node("mark_ready", self._node("mark_ready", mark_ready, summarize_ready))
        workflow.add_edge(START, "select_text")
        workflow.add_edge("select_text", "normalize_text")
        workflow.add_edge("normalize_text", "mark_ready")
        workflow.add_edge("mark_ready", END)
        return workflow
